#!/usr/bin/env python3
"""Publish the Direct 7B LoRA adapter (and a polished model card) to HF Hub.

One command::

    python upload_hf.py \
        --repo-id <username>/yt-ab-qwen2.5-vl-7b-direct \
        --adapter-dir /tmp/kaggle_new7b/runs/both_direct_7b/best_adapter

Offline check (writes the README preview, never touches the network)::

    python upload_hf.py --repo-id test/demo --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_ADAPTER_DIR = "/tmp/kaggle_new7b/runs/both_direct_7b/best_adapter"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DRY_RUN_CARD = Path("/tmp/hf_model_card_preview.md")

MODEL_CARD = """---
base_model: __BASE_MODEL__
library_name: peft
pipeline_tag: image-text-to-text
language:
  - en
license: apache-2.0
tags:
  - youtube
  - vision
  - qlora
  - peft
  - unsloth
  - thumbnail
  - ab-testing
  - preference-model
datasets:
  - custom
---

# YouTube A/B Packaging Scorer — Qwen2.5-VL-7B Direct (QLoRA)

> **82.0% accuracy · 0.1415 Brier** on a frozen 50-pair blind vault — ties
> GPT-6 Luna on accuracy and beats every frontier model on calibration, with
> **$0 teacher cost**. SigLIP 203M baseline: 70.0% / 0.1663 Brier.

This adapter turns `__BASE_MODEL__` into a **pairwise packaging judge**:
given two thumbnails and two titles for the same video, it predicts which
option earns more views. It is trained **teacher-free** (no GPT/Claude labels)
directly on real YouTube A/B outcomes.

## Model details

| Field | Value |
| --- | --- |
| Base model | [`__BASE_MODEL__`](https://huggingface.co/__BASE_MODEL__) |
| Adapter | LoRA / QLoRA (PEFT, Unsloth-compatible) |
| Rank / alpha | 32 / 64 |
| Target modules | Vision tower + language attention & MLP |
| Training data | 2,047 age-matched pairs across 81 channels |
| Objective | Ratio-weighted pairwise BCE, label smoothing 0.05 |
| Calibration | Validation-fit temperature **T = 1.655** |
| Scoring | `logit(A) − logit(B)` at the final prompt token, 1 forward pass |

## Benchmark

Frozen 50-pair vault, identical prompts for every model:

| Model | Accuracy | Brier | Cost |
| --- | ---: | ---: | --- |
| **Direct 7B (this adapter)** | **82.0%** | **0.1415** | **$0** |
| GPT-6 Luna | 82.0% | 0.1491 | API |
| Claude Haiku 5.5 | 80.0% | 0.1557 | API |
| Qwen3.8 Flash | 71.4% | 0.1979 | API |
| SigLIP 203M + 6 KB head | 70.0% | 0.1663 | $0 (CPU) |

A 50/50 blend of this adapter with the distilled-SFT 7B reaches **82.0% /
0.1138 Brier** — the lowest Brier in the project.

## Quickstart

```python
__SNIPPET__
```

Single-pass scores **82.0%**; averaging a forward and an A/B-swapped pass
(divide by `T` before averaging the logits) is the position-debiased variant
(**80.0% / 0.1425 Brier**).

## Training recipe

- **Data:** `train_bulk.jsonl` — 2,047 age-matched BANGER/FLOP pairs from 81
  channels; the 50-pair vault is strictly held out.
- **Prompt:** both thumbnails + both titles, 384×216 thumbnails with YouTube's
  4:3 letterbox bars cropped, 1,024-token context.
- **Loss:** ratio-weighted BCE (`0.5 + 0.5·min(1, log(ratio)/log 30)`) with
  label smoothing `0.05` and 2× A/B swap augmentation, so the model cannot
  learn a position bias.
- **Optimisation:** 2 epochs, lr `1e-4`, effective batch 16, cosine schedule,
  AdamW-8bit on a single free Kaggle T4.
- **Calibration:** temperature grid-fit on a channel-stratified validation
  split **only**; the vault is scored exactly once.

## Demo

- **Free CPU Space** (`app.py` + `requirements_space.txt`): 203M SigLIP +
  a 6 KB antisymmetric linear head — instant, no GPU.
- **GPU / ZeroGPU Space**: set `DEMO_BACKEND=direct7b` and
  `HF_ADAPTER_REPO=__REPO_ID__` to serve this adapter.

## Files

- `adapter_model.safetensors` — LoRA weights (~412 MB)
- `adapter_config.json` — PEFT config (`r=32`, `alpha=64`)
- `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
  `processor_config.json` — Qwen2.5-VL processor/tokenizer files
- `README.md` — this model card

## Intended use & limitations

Intended for **research and creator tooling**: ranking thumbnail/title
candidates, auditing packaging, and as a reward model for preference tuning.
Predictions are probabilistic and reflect the training distribution (English
YouTube, 81 channels); they are not a guarantee of views and should not be
used to make financial or policy decisions. Do not use for spam, clickbait
that violates platform policy, or deceptive content.
"""

INFERENCE_SNIPPET = """import math, torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

BASE, T = "__BASE_MODEL__", 1.655
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "__REPO_ID__").eval()
proc = AutoProcessor.from_pretrained(BASE)

def p_a_wins(a, b, ta, tb):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": f"Title A: {ta}\\nTitle B: {tb}\\nWhich packaging wins? A or B."}]}]
    inp = proc(text=[proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)], images=[a, b], return_tensors="pt").to(model.device)
    with torch.inference_mode(): logits = model(**inp, use_cache=False).logits[0, -1]
    ids = [proc.tokenizer.encode(x, add_special_tokens=False)[0] for x in "AB"]
    return 1 / (1 + math.exp(-(logits[ids[0]] - logits[ids[1]]).item() / T))
"""


def build_model_card(repo_id: str, base_model: str = DEFAULT_BASE_MODEL) -> str:
    snippet = (
        INFERENCE_SNIPPET.replace("__BASE_MODEL__", base_model)
        .replace("__REPO_ID__", repo_id)
        .rstrip()
    )
    return (
        MODEL_CARD.replace("__BASE_MODEL__", base_model)
        .replace("__REPO_ID__", repo_id)
        .replace("__SNIPPET__", snippet)
    )


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.1f} GB"


def list_adapter_files(adapter_dir: Path):
    if not adapter_dir.is_dir():
        return None
    return sorted(
        (path.name, path.stat().st_size)
        for path in adapter_dir.iterdir()
        if path.is_file()
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Upload the Direct 7B LoRA adapter plus a model card to HF Hub."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hub repo, e.g. <username>/yt-ab-qwen2.5-vl-7b-direct.",
    )
    parser.add_argument(
        "--adapter-dir",
        default=DEFAULT_ADAPTER_DIR,
        help="Local PEFT adapter folder to upload.",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="Base model id written into the model card.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Hub repo as private.",
    )
    parser.add_argument(
        "--message",
        default="Upload Direct 7B YouTube A/B LoRA adapter",
        help="Commit message for the upload.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=f"Only write the model card to {DRY_RUN_CARD} (no network calls).",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    adapter_dir = Path(args.adapter_dir).expanduser()
    card = build_model_card(args.repo_id, args.base_model)

    if args.dry_run:
        DRY_RUN_CARD.write_text(card, encoding="utf-8")
        files = list_adapter_files(adapter_dir)
        print("Dry run — no Hugging Face API calls made.")
        print(f"Model card: {DRY_RUN_CARD} ({len(card):,} chars)")
        print(f"Repo id:    {args.repo_id}")
        print(f"Base model: {args.base_model}")
        if files is None:
            print(f"Adapter:    MISSING ({adapter_dir})")
        else:
            total = sum(size for _, size in files)
            print(f"Adapter:    {adapter_dir} ({len(files)} files, {human_size(total)})")
            for name, size in files:
                print(f"  - {name:<28} {human_size(size):>10}")
        print("\n--- model card preview (first 14 lines) ---")
        print("\n".join(card.splitlines()[:14]))
        return 0

    if not adapter_dir.is_dir():
        print(f"Adapter directory not found: {adapter_dir}", file=sys.stderr)
        return 1
    if not (adapter_dir / "adapter_config.json").exists():
        print(
            f"{adapter_dir} does not look like a PEFT adapter "
            "(adapter_config.json is missing).",
            file=sys.stderr,
        )
        return 1

    try:
        from huggingface_hub import HfApi
    except ModuleNotFoundError:
        print(
            "huggingface_hub is not installed. Run:\n\n"
            "  uv pip install huggingface_hub && hf auth login\n",
            file=sys.stderr,
        )
        return 1

    api = HfApi()
    try:
        account = api.whoami()
    except Exception as exc:
        print(
            "Not logged in to Hugging Face. Run:\n\n"
            "  hf auth login\n\n"
            f"then retry (details: {exc})",
            file=sys.stderr,
        )
        return 1
    user = account.get("name") or account.get("user") or "unknown"
    print(f"Authenticated as: {user}")

    try:
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            exist_ok=True,
            private=args.private,
        )
        print(f"Repo ready: https://huggingface.co/{args.repo_id}")
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(adapter_dir),
            commit_message=args.message,
        )
        print(f"Uploaded adapter from {adapter_dir}")

        with tempfile.NamedTemporaryFile(
            "w", suffix=".md", prefix="hf_card_", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(card)
            card_path = handle.name
        try:
            api.upload_file(
                repo_id=args.repo_id,
                repo_type="model",
                path_or_fileobj=card_path,
                path_in_repo="README.md",
                commit_message="Add model card",
            )
        finally:
            os.unlink(card_path)
    except Exception as exc:
        print(f"Upload failed: {exc}", file=sys.stderr)
        return 1

    print(f"Done: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
