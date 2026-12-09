#!/usr/bin/env python3
"""YouTube A/B packaging demo for Hugging Face Spaces (and local Apple Silicon).

Two backends, selected with the ``DEMO_BACKEND`` environment variable:

* ``siglip`` (default, free 24/7 CPU Space): frozen 203M SigLIP image/text
  towers + the 6 KB antisymmetric linear head exported by
  ``train_fast_scorer.py --save-head models/siglip_head.npz``.
* ``direct7b`` (GPU / ZeroGPU Space): the full teacher-free Qwen2.5-VL-7B
  QLoRA scorer (82.0% / 0.1415 Brier) pulled from the Hub via
  ``HF_ADAPTER_REPO``.  Single forward pass over both thumbnails + titles,
  position-debiased with an A/B swap and calibrated at T=1.655.

Local run::

    .venv/bin/python app.py
    DEMO_BACKEND=direct7b HF_ADAPTER_REPO=you/yt-ab-qwen2.5-vl-7b-direct app.py
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

APP_DIR = Path(__file__).resolve().parent

DEMO_BACKEND = os.getenv("DEMO_BACKEND", "siglip").strip().lower()
HEAD_PATH = Path(os.getenv("SIGLIP_HEAD_PATH", APP_DIR / "models" / "siglip_head.npz"))
SIGLIP_MODEL_ID = os.getenv("SIGLIP_MODEL_ID", "google/siglip-base-patch16-384")

HF_BASE_MODEL = os.getenv("HF_BASE_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
HF_ADAPTER_REPO = os.getenv("HF_ADAPTER_REPO", "").strip()
DIRECT_TEMPERATURE = float(os.getenv("DIRECT_TEMPERATURE", "1.655"))
THUMB_SIZE = (384, 216)

BENCHMARK_BANNER = (
    "Direct 7B: <b>82.0%</b> / <b>0.1415</b> Brier &nbsp;·&nbsp; "
    "SigLIP 203M: <b>70%+</b> / <b>0.166</b> Brier"
)


def _identity(function):
    return function


# Optional ZeroGPU support: only wrap the handler for the 7B backend, so the
# free CPU SigLIP Space never touches the `spaces` runtime.
gpu_only = _identity
if DEMO_BACKEND in ("direct7b", "direct_7b", "7b"):
    try:  # pragma: no cover - environment dependent
        import spaces

        gpu_only = spaces.GPU(duration=60)
    except Exception:  # pragma: no cover - environment dependent
        gpu_only = _identity


# ---------------------------------------------------------------------------
# Thumbnail cleanup (must match train_fast_scorer.crop_letterbox exactly)
# ---------------------------------------------------------------------------


def crop_letterbox(image: Image.Image, dark_threshold: float = 22.0, uniform_std: float = 10.0):
    """Trim uniform dark bars from a ~4:3 YouTube ``hqdefault`` thumbnail."""
    width, height = image.size
    if height <= 0 or width <= 0:
        return image
    if abs((width / height) - (4.0 / 3.0)) > 0.12:
        return image

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    row_means = gray.mean(axis=1)
    row_stds = gray.std(axis=1)
    limit = max(1, int(round(height * 0.45)))

    def bar_from_top() -> int:
        count = 0
        for index in range(limit):
            if row_means[index] <= dark_threshold and row_stds[index] <= uniform_std:
                count += 1
            else:
                break
        return count

    def bar_from_bottom() -> int:
        count = 0
        for index in range(limit):
            row = height - 1 - index
            if row_means[row] <= dark_threshold and row_stds[row] <= uniform_std:
                count += 1
            else:
                break
        return count

    top = bar_from_top()
    bottom = bar_from_bottom()
    min_bar = max(2, int(round(height * 0.02)))
    if top < min_bar:
        top = 0
    if bottom < min_bar:
        bottom = 0
    if top + bottom < max(4, int(round(height * 0.04))):
        return image
    if height - top - bottom < height * 0.45:
        return image
    return image.crop((0, top, width, height - bottom))


def prepare_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
    else:
        rgb = Image.fromarray(np.asarray(image)).convert("RGB")
    return crop_letterbox(rgb)


def direct7b_crop(image: Image.Image) -> Image.Image:
    """Letterbox trim used by the Direct 7B training notebook (16:9 center crop)."""
    from PIL import ImageStat

    width, height = image.size
    if width <= 0 or height <= 0:
        return image
    if abs((width / height) - (4.0 / 3.0)) >= 0.08:
        return image
    strip = max(1, int(round(height * 0.12)))
    gray = image.convert("L")
    top_mean = ImageStat.Stat(gray.crop((0, 0, width, strip))).mean[0]
    bottom_mean = ImageStat.Stat(gray.crop((0, height - strip, width, height))).mean[0]
    if top_mean >= 18 or bottom_mean >= 18:
        return image
    target_h = min(height, max(1, int(round(width * 9.0 / 16.0))))
    top = (height - target_h) // 2
    return image.crop((0, top, width, top + target_h))


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    return torch.device("cpu")


def _pooled_output(output):
    """Handle both tensor and ModelOutput returns across transformers versions."""
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    if isinstance(output, (tuple, list)):
        for item in output:
            if hasattr(item, "pooler_output"):
                return item.pooler_output
        return output[0]
    return output


def _sigmoid(value: float) -> float:
    value = max(-60.0, min(60.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


def _clean_title(title: str, fallback: str) -> str:
    text = (title or "").strip()
    return text if text else fallback


# ---------------------------------------------------------------------------
# Backend A: SigLIP 203M + 6 KB antisymmetric head
# ---------------------------------------------------------------------------


class SiglipBackend:
    name = "SigLIP 203M + 6 KB head"

    def __init__(self) -> None:
        if not HEAD_PATH.exists():
            raise RuntimeError(
                f"Missing head file: {HEAD_PATH}. Export it once with "
                "`.venv/bin/python train_fast_scorer.py --save-head "
                "models/siglip_head.npz --no-ensemble` and upload "
                "`models/siglip_head.npz` next to app.py."
            )
        with np.load(HEAD_PATH, allow_pickle=False) as data:
            self.weights = torch.from_numpy(
                np.asarray(data["weights"], dtype=np.float32).copy()
            )
            self.temperature = float(np.asarray(data["temperature"]).reshape(-1)[0])
            self.model_id = str(np.asarray(data["model_id"]).reshape(-1)[0])
            self.vault_accuracy = float(
                np.asarray(data["vault_accuracy"]).reshape(-1)[0]
            )
            self.vault_brier = float(np.asarray(data["vault_brier"]).reshape(-1)[0])
        self.device = choose_device()
        self.processor = None
        self.model = None

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        model = AutoModel.from_pretrained(self.model_id)
        model.eval()
        model.to(self.device)
        self.model = model

    @torch.inference_mode()
    def score(self, image_a, title_a: str, image_b, title_b: str) -> float:
        self._load()
        images = [prepare_image(image_a), prepare_image(image_b)]
        titles = [
            _clean_title(title_a, "Untitled video"),
            _clean_title(title_b, "Untitled video"),
        ]

        image_inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = image_inputs["pixel_values"].to(self.device)
        image_features = _pooled_output(
            self.model.get_image_features(pixel_values=pixel_values)
        )
        image_features = torch.nn.functional.normalize(
            image_features.float(), p=2.0, dim=-1
        )

        text_inputs = self.processor(
            text=titles,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        text_inputs = {
            key: value.to(self.device)
            for key, value in text_inputs.items()
            if key in ("input_ids", "attention_mask")
        }
        text_features = _pooled_output(self.model.get_text_features(**text_inputs))
        text_features = torch.nn.functional.normalize(
            text_features.float(), p=2.0, dim=-1
        )

        align = (image_features * text_features).sum(dim=-1)
        delta = torch.cat(
            [
                image_features[0] - image_features[1],
                text_features[0] - text_features[1],
                (align[0] - align[1]).reshape(1),
            ]
        )
        if delta.numel() != self.weights.numel():
            raise RuntimeError(
                f"Head expects {self.weights.numel()} features but got {delta.numel()}; "
                "re-export models/siglip_head.npz."
            )
        logit = float(torch.dot(delta.cpu(), self.weights))
        return _sigmoid(logit / max(self.temperature, 1e-6))


# ---------------------------------------------------------------------------
# Backend B: Direct 7B QLoRA (GPU / ZeroGPU)
# ---------------------------------------------------------------------------


class Direct7BBackend:
    name = "Direct 7B QLoRA (swap-debiased, T=1.655)"

    def __init__(self) -> None:
        if not HF_ADAPTER_REPO:
            raise RuntimeError(
                "DEMO_BACKEND=direct7b needs HF_ADAPTER_REPO="
                "<username>/yt-ab-qwen2.5-vl-7b-direct. Upload the adapter "
                "with `python upload_hf.py` first."
            )
        self.device = choose_device()
        self.processor = None
        self.model = None
        self.model_name = HF_ADAPTER_REPO
        self.id_a = None
        self.id_b = None

    def _load(self) -> None:
        if self.model is not None:
            return
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(HF_BASE_MODEL)
        self.processor.tokenizer.padding_side = "right"
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

        kwargs = {}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
            except Exception:
                kwargs["torch_dtype"] = torch.float16
            kwargs.setdefault("torch_dtype", torch.float16)
        else:
            kwargs["torch_dtype"] = torch.float32

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            HF_BASE_MODEL, **kwargs
        )
        model = PeftModel.from_pretrained(model, HF_ADAPTER_REPO)
        model.eval()
        self.model = model

        ids = {}
        for letter in ("A", "B"):
            for candidate in (letter, f" {letter}"):
                encoded = self.processor.tokenizer.encode(
                    candidate, add_special_tokens=False
                )
                if len(encoded) == 1:
                    ids[letter] = encoded[0]
                    break
            if letter not in ids:
                raise RuntimeError(f"{letter!r} is not a single token in this tokenizer")
        self.id_a, self.id_b = ids["A"], ids["B"]

    def _prompt(self, title_a: str, title_b: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": (
                            "You are an expert YouTube packaging analyst. Two versions "
                            "of the same video are shown.\n"
                            "Judge from the two thumbnails and the two titles.\n\n"
                            f"Title A: {title_a}\n"
                            f"Title B: {title_b}\n\n"
                            "Thumbnail A is the first image; Thumbnail B is the second "
                            "image.\n\n"
                            "Which option (A or B) will earn more views? "
                            "Reply with ONLY one letter: A or B."
                        ),
                    },
                ],
            }
        ]
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _delta(self, image_a: Image.Image, image_b: Image.Image, title_a: str, title_b: str):
        inputs = self.processor(
            text=[self._prompt(title_a, title_b)],
            images=[image_a, image_b],
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)
        with torch.inference_mode():
            if self.model.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs, use_cache=False)
            else:
                outputs = self.model(**inputs, use_cache=False)
        mask = inputs["attention_mask"][0]
        last_index = int(mask.shape[-1]) - 1
        if not bool(mask[last_index].item()):
            last_index = int(mask.sum().item()) - 1
        pair_logits = outputs.logits[0, last_index, [self.id_a, self.id_b]].float()
        delta = float((pair_logits[0] - pair_logits[1]).item())
        del inputs, outputs, pair_logits, mask
        return delta

    def score(self, image_a, title_a: str, image_b, title_b: str) -> float:
        self._load()
        image_a = direct7b_crop(image_a.convert("RGB")).resize(
            THUMB_SIZE, Image.Resampling.LANCZOS
        )
        image_b = direct7b_crop(image_b.convert("RGB")).resize(
            THUMB_SIZE, Image.Resampling.LANCZOS
        )
        title_a = _clean_title(title_a, "Untitled video")
        title_b = _clean_title(title_b, "Untitled video")

        forward = self._delta(image_a, image_b, title_a, title_b)
        swapped = self._delta(image_b, image_a, title_b, title_a)
        delta = 0.5 * (forward - swapped)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _sigmoid(delta / max(DIRECT_TEMPERATURE, 1e-6))


_BACKEND = None


def get_backend():
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    if DEMO_BACKEND == "siglip":
        _BACKEND = SiglipBackend()
    elif DEMO_BACKEND in ("direct7b", "direct_7b", "7b"):
        _BACKEND = Direct7BBackend()
    else:
        raise RuntimeError(
            f"Unknown DEMO_BACKEND={DEMO_BACKEND!r}; use 'siglip' or 'direct7b'."
        )
    return _BACKEND


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def _verdict_html(p_a: float) -> str:
    winner = "Option A" if p_a >= 0.5 else "Option B"
    other = "Option B" if p_a >= 0.5 else "Option A"
    confidence = p_a if p_a >= 0.5 else 1.0 - p_a
    accent = "#10b981" if p_a >= 0.5 else "#3b82f6"
    return f"""
    <div style="
        border-radius:18px;padding:22px 26px;
        background:linear-gradient(135deg,{accent}1f,{accent}0a);
        border:1px solid {accent}55;text-align:center;">
      <div style="font-size:13px;letter-spacing:.14em;text-transform:uppercase;
                  color:{accent};font-weight:700;margin-bottom:8px;">
        Predicted winner
      </div>
      <div style="font-size:32px;font-weight:800;line-height:1.15;color:#0f172a;">
        {winner} wins
      </div>
      <div style="margin-top:8px;font-size:15px;color:#475569;">
        <b style="color:{accent};font-size:18px;">{confidence * 100:.1f}%</b>
        confidence &nbsp;·&nbsp; {other} {(1.0 - confidence) * 100:.1f}%
      </div>
    </div>
    """


def _warning_html(message: str) -> str:
    return (
        '<div style="border-radius:14px;padding:18px 22px;background:#fff7ed;'
        'border:1px solid #fdba74;color:#9a3412;font-weight:600;">'
        f"{message}</div>"
    )


@gpu_only
def predict(image_a, title_a, image_b, title_b):
    """Return (verdict HTML, probability label dict, metadata markdown)."""
    if image_a is None or image_b is None:
        return (
            _warning_html("Upload both thumbnails — Option A and Option B."),
            None,
            "Waiting for two thumbnails.",
        )

    started = time.perf_counter()
    try:
        backend = get_backend()
        p_a = float(min(1.0, max(0.0, backend.score(image_a, title_a, image_b, title_b))))
    except Exception as exc:  # keep the demo alive and show the real error
        return (
            _warning_html(f"Could not score this pair: {exc}"),
            None,
            "Backend error — see the banner above.",
        )
    latency_ms = (time.perf_counter() - started) * 1000.0

    if isinstance(backend, SiglipBackend):
        meta = (
            f"Backend: **{backend.name}** &nbsp;·&nbsp; "
            f"latency **{latency_ms:.0f} ms** &nbsp;·&nbsp; "
            f"T={backend.temperature:.3f} &nbsp;·&nbsp; "
            f"vault {backend.vault_accuracy * 100:.1f}% / {backend.vault_brier:.4f} Brier"
        )
    else:
        meta = (
            f"Backend: **{backend.name}** &nbsp;·&nbsp; "
            f"latency **{latency_ms:.0f} ms** &nbsp;·&nbsp; "
            f"adapter `{backend.model_name}`"
        )
    return (
        _verdict_html(p_a),
        {"Option A": round(p_a, 4), "Option B": round(1.0 - p_a, 4)},
        meta,
    )


def clear_all():
    return None, "", None, "", _warning_html("Upload both thumbnails to get a prediction."), None, ""


def build_demo():
    import gradio as gr

    backend_label = "SigLIP 203M + 6 KB head (free CPU)" if DEMO_BACKEND == "siglip" else "Direct 7B QLoRA (GPU)"
    with gr.Blocks(theme=gr.themes.Soft(), title="YouTube A/B Packaging Predictor") as demo:
        gr.Markdown(
            "# YouTube A/B Packaging Predictor\n"
            "Which thumbnail + title will earn more views? "
            "Upload both options and get a calibrated win probability."
        )
        gr.HTML(
            '<div style="border-radius:14px;padding:14px 18px;background:#0f172a;'
            'color:#e2e8f0;font-size:14px;line-height:1.5;">'
            f"🏁 <b>Frozen 50-pair vault benchmark</b> &nbsp;—&nbsp; {BENCHMARK_BANNER}"
            "</div>"
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Option A")
                image_a = gr.Image(label="Thumbnail A", type="pil", height=240)
                title_a = gr.Textbox(
                    label="Title A",
                    placeholder="Paste the first video title…",
                    lines=2,
                )
            with gr.Column(scale=1):
                gr.Markdown("### Option B")
                image_b = gr.Image(label="Thumbnail B", type="pil", height=240)
                title_b = gr.Textbox(
                    label="Title B",
                    placeholder="Paste the second video title…",
                    lines=2,
                )

        with gr.Row():
            predict_button = gr.Button("Predict Winner", variant="primary", size="lg")
            clear_button = gr.Button("Clear", variant="secondary", size="lg")

        verdict = gr.HTML(_warning_html("Upload both thumbnails to get a prediction."))
        with gr.Row():
            with gr.Column(scale=1):
                probability = gr.Label(
                    label="Win probability", num_top_classes=2, show_label=True
                )
            with gr.Column(scale=2):
                meta = gr.Markdown("")

        with gr.Accordion("How it works", open=False):
            gr.Markdown(
                f"Active backend: **{backend_label}**.\n\n"
                "- **SigLIP (default):** frozen 203M SigLIP embeddings feed a 6 KB "
                "antisymmetric linear head (`P(A)+P(B)=1` by construction), "
                "calibrated on a channel-grouped CV split.\n"
                "- **Direct 7B:** Qwen2.5-VL-7B QLoRA scores `logit(A) − logit(B)` in a "
                "single forward pass and averages a forward + A/B-swapped pass to remove "
                "position bias (T=1.655).\n"
                "- Thumbnails are auto-cropped to remove YouTube's 4:3 black bars before "
                "embedding.\n\n"
                "The first prediction loads the model (~10–30 s); later calls are cached."
            )

        inputs = [image_a, title_a, image_b, title_b]
        outputs = [verdict, probability, meta]
        predict_button.click(predict, inputs=inputs, outputs=outputs)
        clear_button.click(
            clear_all,
            inputs=None,
            outputs=[image_a, title_a, image_b, title_b, verdict, probability, meta],
        )

        gr.Markdown(
            "<div style='text-align:center;color:#94a3b8;font-size:12px;'>"
            "Built from a 2,047-pair age-matched YouTube dataset · "
            "Qwen2.5-VL-7B QLoRA 82.0% / 0.1415 Brier · no API spend</div>"
        )
    return demo


if __name__ == "__main__":
    build_demo().queue().launch()
