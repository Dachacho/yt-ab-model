#!/usr/bin/env python3
"""Fast SigLIP pairwise thumbnail scorer + automatic 7B ensemble.

Trains a tiny antisymmetric scorer on top of frozen SigLIP image/text
embeddings.  The whole pipeline is designed to run on an Apple Silicon M1
(MPS or CPU) or a Kaggle GPU in a couple of minutes, with no API spend.

Why the scorer is position-debiased
-----------------------------------
For a pair (A, B) we build

    x = [v_a - v_b, t_a - t_b, align_a - align_b]

where ``v`` are L2-normalised image embeddings, ``t`` are L2-normalised title
embeddings and ``align = dot(v, t)``.  Because ``x(B, A) == -x(A, B)`` and the
network has no biases and uses an odd activation, its logit is an odd function
of ``x``.  Therefore ``P(A beats B) + P(B beats A) == 1`` exactly: the model
cannot learn an A/B position bias.

Usage
-----
    uv pip install torch transformers pillow numpy
    .venv/bin/python train_fast_scorer.py
    .venv/bin/python train_fast_scorer.py --self-test
    .venv/bin/python train_fast_scorer.py --no-ensemble --epochs 200

Outputs
-------
    results/siglip_scorer_preds.json
    results/ensemble_7b_siglip_preds.json   (unless --no-ensemble)
    data/siglip_cache.npz                   (embeddings, reused on reruns)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone

CACHE_VERSION = "siglip-cache-v1"
DEFAULT_MODEL_ID = "google/siglip-base-patch16-384"
DEFAULT_TRAIN_BULK = "data/train_bulk.jsonl"
DEFAULT_TRAIN = "data/train.jsonl"
DEFAULT_VAULT = "data/vault.jsonl"
DEFAULT_CACHE = "data/siglip_cache.npz"
DEFAULT_RESULTS_DIR = "results"
DEFAULT_SFT_7B = "sft_7b_swap_preds.json"
DEFAULT_DIRECT_7B = "direct_7b_swap_preds.json"
EPS = 1e-12

# Pre-registered default ensemble weights.  We deliberately do not tune these
# on the vault: the fixed 70/30 blend is the number reported for the ensemble.
DEFAULT_ENSEMBLE_WEIGHTS = (0.70, 0.30)
ENSEMBLE_GRID = ((1.0, 0.0), (0.75, 0.25), (0.70, 0.30), (0.50, 0.50), (0.0, 1.0))

DEFAULT_WEIGHT_DECAYS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

REFERENCE_BENCHMARKS = (
    ("Qwen3.8 Flash", 0.714),
    ("SFT 7B Swap", 0.780),
    ("Claude Haiku 5.5", 0.800),
    ("GPT-6 Luna", 0.820),
)


# ---------------------------------------------------------------------------
# Dependency / CLI helpers
# ---------------------------------------------------------------------------


def missing_dependencies(packages=("torch", "transformers", "PIL", "numpy")):
    missing = []
    for package in packages:
        try:
            found = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(package)
    return missing


def dependency_failure(missing) -> "NoReturn":
    nice = {"PIL": "pillow"}
    names = ", ".join(nice.get(name, name) for name in missing)
    print(f"Missing required package(s): {names}", file=sys.stderr)
    # Keep this exact one-liner: it is the command the user needs to run.
    print("uv pip install torch transformers pillow numpy", file=sys.stderr)
    raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a fast antisymmetric SigLIP scorer on cached embeddings and "
            "optionally blend it with existing 7B swap predictions."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--train-path",
        default=None,
        help=(
            "Training JSONL. Defaults to data/train_bulk.jsonl when it exists, "
            "otherwise data/train.jsonl."
        ),
    )
    parser.add_argument("--vault-path", default=DEFAULT_VAULT, help="Blind pair JSONL.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Hugging Face SigLIP model.")
    parser.add_argument("--batch-size", type=int, default=32, help="Encoding batch size.")
    parser.add_argument("--epochs", type=int, default=200, help="Full-batch training epochs.")
    parser.add_argument("--no-ensemble", action="store_true", help="Skip the 7B ensemble.")
    parser.add_argument(
        "--save-head",
        default=None,
        metavar="PATH",
        help=(
            "Export the trained linear head (weights, temperature, model_id, "
            "vault accuracy/Brier) to a compressed .npz for the Gradio demo."
        ),
    )
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Where preds JSONs live.")
    parser.add_argument("--cache-path", default=DEFAULT_CACHE, help="Embedding cache .npz path.")
    parser.add_argument("--refresh-cache", action="store_true", help="Re-encode all embeddings.")
    parser.add_argument("--device", default=None, help="Override auto device (mps/cuda/cpu).")
    parser.add_argument("--hidden-dim", type=int, default=0, help="0 = linear; >0 = 2-layer tanh MLP.")
    parser.add_argument("--lr", type=float, default=0.05, help="AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed.")
    parser.add_argument("--folds", type=int, default=5, help="Channel-grouped CV folds.")
    parser.add_argument(
        "--temp-7b",
        type=float,
        default=1.0,
        help=(
            "Fixed temperature applied to 7B logits before blending. Default 1.0 "
            "means no vault-tuned calibration; set >1 to shrink overconfident 7B output."
        ),
    )
    parser.add_argument(
        "--ensemble-weights",
        default="0.75,0.25",
        help="Comma-separated extra weights to test in the comparison table.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline synthetic unit tests (no model download, torch optional).",
    )
    return parser


# ---------------------------------------------------------------------------
# Small numerical helpers (numpy only; shared by training and self-test)
# ---------------------------------------------------------------------------


def sigmoid(z):
    import numpy as np

    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    ez = np.exp(z[~positive])
    out[~positive] = ez / (1.0 + ez)
    return out


def logit(p, eps=1e-6):
    import numpy as np

    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def ratio_weight(ratio: float) -> float:
    """0.5 + 0.5 * min(1, log(ratio) / log(30))."""
    ratio = max(float(ratio), 1.0)
    return 0.5 + 0.5 * min(1.0, math.log(ratio) / math.log(30.0))


def weighted_bce(logits, labels, weights):
    import numpy as np

    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    losses = np.logaddexp(0.0, z) - y * z
    return float(np.sum(w * losses) / max(np.sum(w), EPS))


def brier_score(logits, labels, temperature=1.0):
    import numpy as np

    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((sigmoid(z) - y) ** 2))


def fit_temperature(logits, labels, grid_min=0.05, grid_max=50.0, n_grid=241):
    """Fit a positive scalar T minimizing Brier on the supplied logits.

    A coarse log-space grid avoids local minima, then a golden-section search
    refines the best bracket.  Works with pure numpy (no scipy needed).
    """
    import numpy as np

    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if z.size == 0 or np.allclose(z, z[0]):
        return 1.0, brier_score(z, y, 1.0) if z.size else 0.0

    def objective(log_t):
        return brier_score(z, y, math.exp(float(log_t)))

    grid = np.linspace(math.log(grid_min), math.log(grid_max), n_grid)
    values = np.array([objective(t) for t in grid])
    best = int(np.argmin(values))
    lo = float(grid[max(best - 1, 0)])
    hi = float(grid[min(best + 1, len(grid) - 1)])

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = objective(c)
    fd = objective(d)
    for _ in range(70):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = objective(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = objective(d)

    temperature = math.exp(0.5 * (lo + hi))
    return temperature, objective(math.log(temperature))


def grouped_folds(channels, n_splits: int, seed: int = 13):
    """Deterministic channel-grouped folds, balanced by pair count."""
    counts = Counter(channels)
    unique = sorted(counts)
    rng = random.Random(seed)
    rng.shuffle(unique)
    tie_break = {channel: rng.random() for channel in unique}
    unique.sort(key=lambda channel: (-counts[channel], tie_break[channel]))

    k = max(1, min(int(n_splits), len(unique)))
    folds = [[] for _ in range(k)]
    loads = [0] * k
    for channel in unique:
        target = min(range(k), key=lambda index: (loads[index], index))
        folds[target].append(channel)
        loads[target] += counts[channel]
    return [set(fold) for fold in folds]


# ---------------------------------------------------------------------------
# Data / image helpers
# ---------------------------------------------------------------------------


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_train_path(explicit: str | None) -> str:
    if explicit:
        if not os.path.exists(explicit):
            raise SystemExit(f"Training file not found: {explicit}")
        return explicit
    for candidate in (DEFAULT_TRAIN_BULK, DEFAULT_TRAIN):
        if os.path.exists(candidate):
            return candidate
    raise SystemExit(
        f"No training data found. Expected {DEFAULT_TRAIN_BULK} or {DEFAULT_TRAIN}."
    )


def crop_letterbox(image, dark_threshold: float = 22.0, uniform_std: float = 10.0):
    """Crop uniform dark bars from a ~4:3 thumbnail.

    Many YouTube thumbs are 4:3 with black letterboxing above/below the real
    16:9 artwork.  Feeding those bars to SigLIP wastes pixels and changes the
    embedding, so detect and remove them before resizing.  If the image is not
    close to 4:3, or no dark uniform bars are found, return it untouched.
    """
    import numpy as np

    width, height = image.size
    if height <= 0 or width <= 0:
        return image
    aspect = width / height
    if abs(aspect - 4.0 / 3.0) > 0.12:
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


def _sha1(*parts) -> str:
    digest = hashlib.sha1()
    for part in parts:
        digest.update(str(part).encode("utf-8", "surrogatepass"))
        digest.update(b"\0")
    return digest.hexdigest()


def image_cache_key(model_id: str, path: str) -> str:
    return "img_" + _sha1(CACHE_VERSION, model_id, os.path.abspath(path))


def text_cache_key(model_id: str, title: str) -> str:
    return "txt_" + _sha1(CACHE_VERSION, model_id, title.strip())


def load_embedding_cache(path: str):
    import numpy as np

    cache = {}
    if not os.path.exists(path):
        return cache
    try:
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                cache[key] = np.asarray(data[key], dtype=np.float32)
    except Exception as exc:  # corrupt/old cache should never be fatal
        print(f"Warning: could not read embedding cache {path}: {exc}", file=sys.stderr)
        cache = {}
    return cache


def save_embedding_cache(path: str, cache: dict) -> None:
    import numpy as np

    if not cache:
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temp = f"{path}.tmp.{os.getpid()}.npz"
    np.savez_compressed(temp, **cache)
    os.replace(temp, path)


# ---------------------------------------------------------------------------
# SigLIP encoding
# ---------------------------------------------------------------------------


def choose_device(requested: str | None):
    import torch

    if requested:
        return torch.device(requested)
    try:
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _pooled_output(output):
    """Return the pooled tensor from old (tensor) and new (ModelOutput) APIs."""
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    if isinstance(output, (tuple, list)):
        for item in output:
            if hasattr(item, "pooler_output"):
                return item.pooler_output
        return output[0]
    return output


def _l2_normalize_torch(features):
    import torch

    features = features.float()
    return torch.nn.functional.normalize(features, p=2.0, dim=-1)


def ensure_embeddings(
    records: list[dict],
    model_id: str,
    cache_path: str,
    batch_size: int,
    device,
    refresh: bool = False,
):
    """Encode every unique thumbnail and title exactly once, with npz caching."""
    import numpy as np
    import torch
    from PIL import Image

    cache = {} if refresh else load_embedding_cache(cache_path)
    paths = sorted({row["thumb_a"] for row in records} | {row["thumb_b"] for row in records})
    titles = sorted({row["title_a"] for row in records} | {row["title_b"] for row in records})

    missing_files = [path for path in paths if not os.path.exists(path)]
    if missing_files:
        raise SystemExit(f"Thumbnail not found: {missing_files[0]}")

    path_keys = {path: image_cache_key(model_id, path) for path in paths}
    title_keys = {title: text_cache_key(model_id, title) for title in titles}

    missing_paths = [path for path in paths if path_keys[path] not in cache]
    missing_titles = [title for title in titles if title_keys[title] not in cache]

    print(
        f"Embeddings: {len(paths)} unique images, {len(titles)} unique titles; "
        f"{len(missing_paths)} images / {len(missing_titles)} titles missing from cache."
    )
    if not missing_paths and not missing_titles:
        print(f"Cache hit: loaded {len(cache)} vectors from {cache_path}.")
        return cache, device

    from transformers import AutoModel, AutoProcessor

    print(f"Loading {model_id} on {device} ...")
    started = time.time()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    model.to(device)
    print(f"Model loaded in {time.time() - started:.1f}s.")

    # Images ---------------------------------------------------------------
    if missing_paths:
        print(f"Encoding {len(missing_paths)} images (batch_size={batch_size}) ...")
        for start in range(0, len(missing_paths), batch_size):
            chunk = missing_paths[start : start + batch_size]
            images = []
            for path in chunk:
                with Image.open(path) as handle:
                    images.append(crop_letterbox(handle.convert("RGB")))
            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            with torch.inference_mode():
                features = _pooled_output(model.get_image_features(pixel_values=pixel_values))
            features = _l2_normalize_torch(features).cpu().numpy().astype(np.float32)
            for path, vector in zip(chunk, features):
                cache[path_keys[path]] = vector
            done = min(start + batch_size, len(missing_paths))
            if done == len(missing_paths) or (start // batch_size) % 5 == 0:
                print(f"  images {done}/{len(missing_paths)}")
        save_embedding_cache(cache_path, cache)

    # Titles ---------------------------------------------------------------
    if missing_titles:
        print(f"Encoding {len(missing_titles)} titles (batch_size={batch_size}) ...")
        for start in range(0, len(missing_titles), batch_size):
            chunk = missing_titles[start : start + batch_size]
            inputs = processor(
                text=[title.strip() for title in chunk],
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            text_inputs = {
                key: value.to(device)
                for key, value in inputs.items()
                if key in ("input_ids", "attention_mask")
            }
            with torch.inference_mode():
                features = _pooled_output(model.get_text_features(**text_inputs))
            features = _l2_normalize_torch(features).cpu().numpy().astype(np.float32)
            for title, vector in zip(chunk, features):
                cache[title_keys[title]] = vector
            done = min(start + batch_size, len(missing_titles))
            if done == len(missing_titles) or (start // batch_size) % 5 == 0:
                print(f"  titles {done}/{len(missing_titles)}")
        save_embedding_cache(cache_path, cache)

    print(f"Embedding cache saved to {cache_path} ({len(cache)} vectors).")
    return cache, device


def build_pair_features(records: list[dict], cache: dict, model_id: str):
    """Return X, y, weights and per-pair alignment diagnostics.

    x = concat([v_a - v_b, t_a - t_b, [align_a - align_b]]).
    x(B, A) == -x(A, B), which is what makes the scorer exactly antisymmetric.
    """
    import numpy as np

    features = []
    labels = []
    weights = []
    diagnostics = []
    for row in records:
        image_a = cache[image_cache_key(model_id, row["thumb_a"])]
        image_b = cache[image_cache_key(model_id, row["thumb_b"])]
        text_a = cache[text_cache_key(model_id, row["title_a"])]
        text_b = cache[text_cache_key(model_id, row["title_b"])]
        if image_a.shape != image_b.shape or text_a.shape != text_b.shape:
            raise SystemExit("Cache contains inconsistent embedding dimensions; use --refresh-cache.")
        align_a = float(np.dot(image_a, text_a))
        align_b = float(np.dot(image_b, text_b))
        features.append(
            np.concatenate(
                [
                    image_a - image_b,
                    text_a - text_b,
                    np.asarray([align_a - align_b], dtype=np.float32),
                ]
            ).astype(np.float32)
        )
        labels.append(1.0 if row["winner"] == "A" else 0.0)
        weights.append(ratio_weight(row["ratio"]))
        diagnostics.append({"align_a": align_a, "align_b": align_b})

    return (
        np.stack(features).astype(np.float32),
        np.asarray(labels, dtype=np.float32),
        np.asarray(weights, dtype=np.float32),
        diagnostics,
    )


# ---------------------------------------------------------------------------
# Antisymmetric torch scorer
# ---------------------------------------------------------------------------


def build_torch_scorer(input_dim: int, hidden_dim: int):
    """Create a bias-free scorer; tanh keeps the 2-layer variant odd."""
    import torch
    from torch import nn

    class AntisymmetricScorer(nn.Module):
        def __init__(self, dim: int, hidden: int):
            super().__init__()
            if hidden and hidden > 0:
                self.net = nn.Sequential(
                    nn.Linear(dim, hidden, bias=False),
                    nn.Tanh(),
                    nn.Linear(hidden, 1, bias=False),
                )
            else:
                self.net = nn.Linear(dim, 1, bias=False)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    return AntisymmetricScorer(input_dim, hidden_dim)


def train_torch_model(X, y, weights, args, weight_decay: float, device, seed: int):
    import numpy as np
    import torch

    torch.manual_seed(seed)
    model = build_torch_scorer(X.shape[1], args.hidden_dim)
    model.to(device)
    X_tensor = torch.from_numpy(np.ascontiguousarray(X)).to(device)
    y_tensor = torch.from_numpy(np.ascontiguousarray(y)).to(device)
    w_tensor = torch.from_numpy(np.ascontiguousarray(weights)).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=float(weight_decay)
    )
    for _ in range(max(1, args.epochs)):
        optimizer.zero_grad(set_to_none=True)
        logits = model(X_tensor)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y_tensor, weight=w_tensor
        )
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def predict_torch(model, X, device) -> "object":
    import numpy as np
    import torch

    with torch.inference_mode():
        logits = model(torch.from_numpy(np.ascontiguousarray(X)).to(device))
    return logits.detach().float().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Cross-validation / calibration
# ---------------------------------------------------------------------------


def cross_validate(X, y, weights, channels, args, device):
    import numpy as np

    folds = grouped_folds(channels, args.folds, seed=args.seed)
    weight_decays = sorted(set(DEFAULT_WEIGHT_DECAYS))
    results = []
    oof_by_decay = {}

    print(f"Channel-grouped CV: {len(folds)} folds, tuning over {len(weight_decays)} weight decays.")
    for weight_decay in weight_decays:
        oof = np.zeros(len(y), dtype=np.float64)
        started = time.time()
        for fold in folds:
            val_idx = [i for i, channel in enumerate(channels) if channel in fold]
            train_idx = [i for i, channel in enumerate(channels) if channel not in fold]
            model = train_torch_model(
                X[train_idx],
                y[train_idx],
                weights[train_idx],
                args,
                weight_decay,
                device,
                args.seed,
            )
            oof[val_idx] = predict_torch(model, X[val_idx], device)
        loss = weighted_bce(oof, y, weights)
        accuracy = float(np.mean((oof >= 0.0) == (y >= 0.5)))
        results.append(
            {"weight_decay": weight_decay, "val_bce": loss, "oof_accuracy": accuracy}
        )
        oof_by_decay[weight_decay] = oof
        print(
            f"  wd={weight_decay:<5g} val_BCE={loss:.4f} "
            f"OOF_acc={accuracy * 100:5.1f}% ({time.time() - started:.1f}s)"
        )

    best = min(results, key=lambda item: (item["val_bce"], item["weight_decay"]))
    return best, oof_by_decay[best["weight_decay"]], results, folds


# ---------------------------------------------------------------------------
# Prediction payloads
# ---------------------------------------------------------------------------


def _prediction_records(records, p_a, extras=None, note_prefix: str = ""):
    import numpy as np

    extras = extras or {}
    predictions = []
    correct_count = 0
    choices = []
    for index, (row, probability) in enumerate(zip(records, p_a)):
        probability = float(np.clip(probability, 0.0, 1.0))
        pick = "A" if probability >= 0.5 else "B"
        confidence = probability if pick == "A" else 1.0 - probability
        correct = pick == row["winner"]
        correct_count += int(correct)
        choices.append(pick)
        item = {
            "pair_id": row["pair_id"],
            "channel": row["channel"],
            "winner": row["winner"],
            "pick": pick,
            "confidence": confidence,
            "p_a": probability,
            "brier": (confidence - (1.0 if correct else 0.0)) ** 2,
            "invalid": False,
        }
        item.update(extras.get(row["pair_id"], {}))
        if note_prefix:
            detail = item.pop("thought_detail", "")
            item["thought"] = f"{note_prefix}{detail}"
        predictions.append(item)

    n = len(predictions)
    metrics = {
        "accuracy": correct_count / n if n else None,
        "brier": sum(item["brier"] for item in predictions) / n if n else None,
        "n": n,
        "invalid": 0,
        "a_picks": choices.count("A"),
        "b_picks": choices.count("B"),
    }
    return predictions, metrics


def save_payload(results_dir: str, filename: str, payload: dict) -> str:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return path


def export_head(model, path, temperature, model_id, metrics, hidden_dim=0) -> str:
    """Write the tiny antisymmetric linear head for the Gradio demo.

    The .npz holds exactly what ``app.py`` needs to score a pair offline:
    a flat float32 weight vector, the fitted temperature, and provenance.
    """
    import numpy as np

    if hidden_dim and hidden_dim > 0:
        raise SystemExit(
            "--save-head only supports the linear head (--hidden-dim 0); "
            "the demo loads a single weight vector."
        )

    chunks = []
    for _, parameter in model.named_parameters():
        chunks.append(parameter.detach().float().cpu().numpy().reshape(-1))
    if not chunks:
        raise SystemExit("Model has no parameters to export.")
    weights = np.concatenate(chunks).astype(np.float32)
    if weights.ndim != 1 or weights.size == 0:
        raise SystemExit("Trained head has no weights to export.")

    if not str(path).endswith(".npz"):
        path = f"{path}.npz"
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez_compressed(
        path,
        weights=weights,
        temperature=np.float32(temperature),
        model_id=np.array(str(model_id)),
        vault_accuracy=np.float32(metrics.get("accuracy") or 0.0),
        vault_brier=np.float32(metrics.get("brier") or 0.0),
    )
    return path


def print_model_row(name: str, metrics: dict, extra: str = ""):
    accuracy = metrics.get("accuracy")
    brier = metrics.get("brier")
    acc_text = "--" if accuracy is None else f"{accuracy * 100:5.1f}%"
    brier_text = "--" if brier is None else f"{brier:.4f}"
    print(f"  {name:<24} acc={acc_text}  brier={brier_text:<8} n={metrics.get('n', 0):<3}{extra}")


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------


def _load_optional_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _symmetric_7b_logit(record: dict) -> float | None:
    """Position-debiased 7B logit.

    The swap runs already store ``p_orig_a``, the probability that the
    *original* A wins averaged over both prompt orders.  Prefer that clean
    swap-calibrated probability; fall back to averaging the forward/swap
    logits when it is absent.  In the swap run ``p_a_swapped`` is the
    probability assigned to the side occupying position A *after* the swap,
    so the original A probability is ``1 - p_a_swapped``.
    """
    if isinstance(record.get("p_orig_a"), (int, float)):
        return float(logit(record["p_orig_a"]))
    forward = record.get("p_a_forward")
    swapped = record.get("p_a_swapped")
    if isinstance(forward, (int, float)) and isinstance(swapped, (int, float)):
        return float(0.5 * (logit(forward) + logit(1.0 - float(swapped))))
    confidence = record.get("confidence")
    pick = record.get("pick")
    if isinstance(confidence, (int, float)) and pick in ("A", "B"):
        p_a = float(confidence) if pick == "A" else 1.0 - float(confidence)
        return float(logit(p_a))
    return None


def load_7b_logits(results_dir: str):
    sources = []
    by_pair = {}
    for filename in (DEFAULT_SFT_7B, DEFAULT_DIRECT_7B):
        payload = _load_optional_json(os.path.join(results_dir, filename))
        if not payload:
            continue
        source_logits = {}
        source_pairs = set()
        for record in payload.get("predictions") or []:
            value = _symmetric_7b_logit(record)
            if value is not None:
                source_logits[record["pair_id"]] = value
                source_pairs.add(record["pair_id"])
        if source_logits:
            sources.append((filename, source_logits, payload.get("metrics") or {}))
            for pair_id, value in source_logits.items():
                by_pair.setdefault(pair_id, []).append(value)
    if not by_pair:
        return None, {}, []
    consensus = {
        pair_id: float(sum(values) / len(values)) for pair_id, values in by_pair.items()
    }
    return consensus, by_pair, sources


def run_ensemble(records, scorer_predictions, args):
    import numpy as np

    consensus, _, sources = load_7b_logits(args.results_dir)
    if not consensus:
        print(
            f"\nNo 7B swap predictions found in {args.results_dir}/ "
            f"({DEFAULT_SFT_7B} or {DEFAULT_DIRECT_7B}); skipping ensemble."
        )
        return

    source_names = ", ".join(filename for filename, _, _ in sources)
    print(f"\n7B sources: {source_names}")
    scorer_by_pair = {item["pair_id"]: item for item in scorer_predictions}
    usable = [row for row in records if row["pair_id"] in consensus]
    if len(usable) != len(records):
        print(f"Warning: {len(records) - len(usable)} vault pairs have no 7B prediction.")

    # Use the *calibrated* SigLIP probability (temperature already applied),
    # then convert back to a logit for a clean logit-space blend.
    z_siglip = np.asarray(
        [logit(scorer_by_pair[row["pair_id"]]["p_a"]) for row in usable],
        dtype=np.float64,
    )
    z_7b = np.asarray([consensus[row["pair_id"]] / max(args.temp_7b, EPS) for row in usable])
    y = np.asarray([1.0 if row["winner"] == "A" else 0.0 for row in usable])

    extra_weights = []
    for chunk in args.ensemble_weights.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            weight = float(chunk)
            extra_weights.append((weight, 1.0 - weight))
        except ValueError:
            pass
    candidates = list(ENSEMBLE_GRID)
    for pair in extra_weights:
        if pair not in candidates:
            candidates.append(pair)
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))

    print("\nBlend grid (7B / SigLIP):")
    print("  weights        accuracy   brier")
    scored = []
    for weight_7b, weight_siglip in candidates:
        z = weight_7b * z_7b + weight_siglip * z_siglip
        probability = sigmoid(z)
        accuracy = float(np.mean((probability >= 0.5) == (y >= 0.5)))
        brier = float(np.mean((probability - y) ** 2))
        scored.append((weight_7b, weight_siglip, accuracy, brier, z))
        marker = "  <-- default" if (weight_7b, weight_siglip) == DEFAULT_ENSEMBLE_WEIGHTS else ""
        print(
            f"  {weight_7b:.2f} / {weight_siglip:.2f}      {accuracy * 100:5.1f}%"
            f"     {brier:.4f}{marker}"
        )

    default = next(
        item for item in scored if (item[0], item[1]) == DEFAULT_ENSEMBLE_WEIGHTS
    )
    _, _, _, _, z_blend = default
    p_blend = sigmoid(z_blend)

    extras = {}
    for index, row in enumerate(usable):
        pair_id = row["pair_id"]
        extras[pair_id] = {
            "p_a_7b": float(sigmoid(z_7b[index])),
            "p_a_siglip": float(sigmoid(z_siglip[index])),
            "logit": float(z_blend[index]),
            "thought": (
                f"logit blend {DEFAULT_ENSEMBLE_WEIGHTS[0]:.2f}*7B + "
                f"{DEFAULT_ENSEMBLE_WEIGHTS[1]:.2f}*SigLIP (fixed pre-registered weights)."
            ),
        }

    predictions, metrics = _prediction_records(usable, p_blend, extras)
    payload = {
        "label": "ensemble_7b_siglip",
        "model": f"{source_names} + siglip_scorer",
        "mode": "both",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "ensemble": {
            "default_weights": list(DEFAULT_ENSEMBLE_WEIGHTS),
            "weights_are_vault_tuned": False,
            "temperature_7b": args.temp_7b,
            "sources": [filename for filename, _, _ in sources],
            "blend_space": "logit",
        },
        "predictions": predictions,
    }
    path = save_payload(args.results_dir, "ensemble_7b_siglip_preds.json", payload)
    print(f"\nWrote {path}")
    print_model_row("Ensemble 70/30", metrics, " (fixed default)")

    return payload


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def run(args) -> int:
    import numpy as np

    train_path = resolve_train_path(args.train_path)
    if not os.path.exists(args.vault_path):
        raise SystemExit(f"Vault file not found: {args.vault_path}")

    train_rows = load_jsonl(train_path)
    vault_rows = load_jsonl(args.vault_path)
    channels = [row["channel"] for row in train_rows]
    if not train_rows:
        raise SystemExit(f"No training pairs in {train_path}")
    if not vault_rows:
        raise SystemExit(f"No vault pairs in {args.vault_path}")

    print("=" * 78)
    print("Fast SigLIP pairwise scorer")
    print("=" * 78)
    print(f"Training: {train_path} ({len(train_rows)} pairs, {len(set(channels))} channels)")
    print(f"Vault:    {args.vault_path} ({len(vault_rows)} pairs)")
    print(f"Model:    {args.model_id}")

    device = choose_device(args.device)
    print(f"Device:   {device}")

    all_rows = train_rows + vault_rows
    cache, device = ensure_embeddings(
        all_rows,
        args.model_id,
        args.cache_path,
        args.batch_size,
        device,
        refresh=args.refresh_cache,
    )

    X, y, weights, _ = build_pair_features(train_rows, cache, args.model_id)
    X_vault, y_vault, weights_vault, diagnostics = build_pair_features(
        vault_rows, cache, args.model_id
    )
    print(f"Features: {X.shape[1]}-d, train weight range {weights.min():.2f}-{weights.max():.2f}")

    best, oof_logits, cv_results, folds = cross_validate(
        X, y, weights, channels, args, device
    )
    temperature, calibrated_oof_brier = fit_temperature(oof_logits, y)
    raw_oof_brier = brier_score(oof_logits, y, 1.0)
    oof_accuracy = float(np.mean((sigmoid(oof_logits) >= 0.5) == (y >= 0.5)))
    print(
        f"\nCV winner: weight_decay={best['weight_decay']:g}, "
        f"OOF acc={oof_accuracy * 100:.1f}%, "
        f"Brier {raw_oof_brier:.4f} -> {calibrated_oof_brier:.4f} at T={temperature:.3f}"
    )

    print("\nTraining final scorer on all training pairs ...")
    model = train_torch_model(
        X, y, weights, args, best["weight_decay"], device, args.seed
    )
    vault_logits = predict_torch(model, X_vault, device)
    p_vault = sigmoid(vault_logits / temperature)

    extras = {}
    for row, diagnostic, z, probability in zip(
        vault_rows, diagnostics, vault_logits, p_vault
    ):
        extras[row["pair_id"]] = {
            "p_a_raw": float(sigmoid(z)),
            "logit": float(z),
            "temperature": float(temperature),
            "align_a": diagnostic["align_a"],
            "align_b": diagnostic["align_b"],
            "thought_detail": (
                f" align(A)={diagnostic['align_a']:.4f}, "
                f"align(B)={diagnostic['align_b']:.4f}, "
                f"logit={z:+.4f}, T={temperature:.3f}."
            ),
        }

    prefix = (
        "Antisymmetric SigLIP scorer (A-B features only; "
        "P(A,B)+P(B,A)=1 by construction):"
    )
    predictions, metrics = _prediction_records(
        vault_rows, p_vault, extras, note_prefix=prefix
    )

    if args.save_head:
        head_path = export_head(
            model,
            args.save_head,
            temperature,
            args.model_id,
            metrics,
            hidden_dim=args.hidden_dim,
        )
        size_kb = os.path.getsize(head_path) / 1024.0
        print(f"\nWrote demo head: {head_path} ({size_kb:.1f} KB)")

    payload = {
        "label": "siglip_scorer",
        "model": f"{args.model_id} + antisymmetric scorer",
        "mode": "both",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "training": {
            "train_path": train_path,
            "n_train": len(train_rows),
            "n_channels": len(set(channels)),
            "feature_dim": int(X.shape[1]),
            "hidden_dim": args.hidden_dim,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": best["weight_decay"],
            "temperature": temperature,
            "cv_folds": len(folds),
            "oof_accuracy": oof_accuracy,
            "oof_brier_raw": raw_oof_brier,
            "oof_brier_calibrated": calibrated_oof_brier,
            "ratio_weight": "0.5 + 0.5 * min(1, log(ratio)/log(30))",
            "antisymmetric": True,
        },
        "predictions": predictions,
    }
    path = save_payload(args.results_dir, "siglip_scorer_preds.json", payload)
    print(f"\nWrote {path}")

    # Comparison table ------------------------------------------------------
    print("\n" + "-" * 78)
    print("Vault comparison")
    print("-" * 78)
    for name, accuracy in REFERENCE_BENCHMARKS:
        print(f"  {name:<24} acc={accuracy * 100:5.1f}%")
    print_model_row("SigLIP scorer", metrics)
    if not args.no_ensemble:
        run_ensemble(vault_rows, predictions, args)
    print("-" * 78)
    return 0


# ---------------------------------------------------------------------------
# Offline self-test
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    missing = missing_dependencies(("numpy",))
    if missing:
        dependency_failure(missing)
    import numpy as np

    print("Offline self-test (synthetic embeddings; no model download)")

    # 1. Exact antisymmetry on a synthetic pair, linear and 2-layer.
    rng = np.random.default_rng(7)
    dim = 24
    x = rng.normal(size=dim).astype(np.float64)
    x /= np.linalg.norm(x)
    w = rng.normal(size=dim).astype(np.float64)
    logits = np.array([x @ w, (-x) @ w])
    probabilities = sigmoid(logits)
    total = probabilities[0] + probabilities[1]
    assert abs(total - 1.0) <= 1e-12, f"numpy mirror not antisymmetric: {total}"
    assert np.isclose(logits[0], -logits[1], atol=1e-12)
    print(f"  PASS numpy antisymmetry: p(A,B)+p(B,A)={total:.17g}")

    # If torch is installed, exercise the real model class too.
    if importlib.util.find_spec("torch") is not None:
        import torch

        for hidden in (0, 16):
            model = build_torch_scorer(dim, hidden)
            model.eval()
            with torch.inference_mode():
                z = model(torch.tensor(np.stack([x, -x]), dtype=torch.float32))
                p = torch.sigmoid(z)
                p_sum = (p[0] + p[1]).item()
                z_sum = (z[0] + z[1]).item()
            assert abs(p_sum - 1.0) <= 1e-6, (hidden, p_sum)
            assert abs(z_sum) <= 1e-6, (hidden, z_sum)
        print("  PASS torch antisymmetry: linear and 2-layer tanh (bias=False)")
    else:
        print("  SKIP torch antisymmetry (torch not installed; numpy mirror passed)")

    # 2. Ratio weighting formula and monotonicity.
    assert ratio_weight(1.0) == 0.5
    assert ratio_weight(30.0) == 1.0
    assert ratio_weight(900.0) == 1.0
    assert ratio_weight(6.0) > 0.5
    assert ratio_weight(6.0) < ratio_weight(12.0) < ratio_weight(30.0)
    expected = 0.5 + 0.5 * math.log(6.0) / math.log(30.0)
    assert math.isclose(ratio_weight(6.0), expected, rel_tol=1e-12)
    print("  PASS ratio weights: r=1 -> 0.5, r=30 -> 1.0, monotone, capped")

    # 3. Channel-grouped folds: every channel appears once, no leakage.
    channels = ["a"] * 8 + ["b"] * 7 + ["c"] * 6 + ["d"] * 5 + ["e"] * 4 + ["f"] * 3
    folds = grouped_folds(channels, 5, seed=11)
    seen = []
    for fold in folds:
        seen.extend(fold)
        assert len(fold) < len(set(channels)), "an entire dataset became one fold"
    assert sorted(seen) == sorted(set(channels))
    assert all(isinstance(fold, set) for fold in folds)
    print(f"  PASS grouped CV: {len(folds)} folds, channels={sorted(seen)}")

    # 4. CV training + temperature calibration on synthetic embeddings.
    if importlib.util.find_spec("torch") is not None:
        from types import SimpleNamespace

        n, dim, n_channels = 120, 12, 4
        synthetic_labels = rng.integers(0, 2, size=n).astype(np.float32)
        signal = rng.normal(size=dim).astype(np.float32)
        synthetic_x = rng.normal(scale=2.4, size=(n, dim)).astype(np.float32)
        synthetic_x += (synthetic_labels * 2.0 - 1.0)[:, None] * signal[None, :]
        synthetic_weights = np.linspace(0.5, 1.0, n).astype(np.float32)
        synthetic_channels = [f"ch{index % n_channels}" for index in range(n)]
        cv_args = SimpleNamespace(epochs=30, hidden_dim=0, lr=0.1, seed=3, folds=2)
        best_cv, oof, cv_results, cv_folds = cross_validate(
            synthetic_x,
            synthetic_labels,
            synthetic_weights,
            synthetic_channels,
            cv_args,
            torch.device("cpu"),
        )
        assert len(cv_folds) == 2
        assert np.all(np.isfinite(oof))
        assert best_cv["oof_accuracy"] > 0.65, best_cv
        temperature, calibrated = fit_temperature(oof, synthetic_labels)
        raw = brier_score(oof, synthetic_labels)
        assert temperature > 0.0 and math.isfinite(temperature)
        assert calibrated <= raw + 1e-9, (raw, calibrated)
        print(
            f"  PASS synthetic CV: OOF acc={best_cv['oof_accuracy'] * 100:.1f}%, "
            f"T={temperature:.3f}, Brier {raw:.4f} -> {calibrated:.4f}"
        )
    else:
        print("  SKIP synthetic CV (torch not installed)")

    # 5. Calibration on deliberately overconfident, noisy logits.
    n = 400
    labels = rng.integers(0, 2, size=n).astype(np.float64)
    true_logits = (labels * 2.0 - 1.0) * 4.0
    noisy_logits = true_logits + rng.normal(scale=4.0, size=n)
    temperature, calibrated = fit_temperature(noisy_logits, labels)
    raw = brier_score(noisy_logits, labels)
    assert temperature > 0.0 and math.isfinite(temperature)
    assert calibrated <= raw + 1e-9, (raw, calibrated)
    print(f"  PASS temperature fit: T={temperature:.3f}, Brier {raw:.4f} -> {calibrated:.4f}")

    # 6. Letterbox crop: synthetic 4:3 image with black bars.
    if importlib.util.find_spec("PIL") is not None:
        from PIL import Image

        art = np.full((360, 480, 3), 128, dtype=np.uint8)
        art[60:300] = 200
        art[:60] = 0
        art[300:] = 0
        cropped = crop_letterbox(Image.fromarray(art))
        assert cropped.size == (480, 240), cropped.size
        untouched = crop_letterbox(Image.fromarray(np.full((270, 480, 3), 128, dtype=np.uint8)))
        assert untouched.size == (480, 270)
        print("  PASS letterbox crop: 480x360 -> 480x240; non-4:3 untouched")
    else:
        print("  SKIP letterbox crop (Pillow not installed)")

    print("All offline self-tests passed.")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    missing = missing_dependencies(("torch", "transformers", "PIL", "numpy"))
    if missing:
        dependency_failure(missing)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
