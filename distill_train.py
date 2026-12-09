#!/usr/bin/env python3
"""Distil GPT-6 Luna teacher labels for the distilled-SFT stage.

Reads  ./data/train.jsonl
Writes ./data/train_distilled.jsonl   (the cache; re-run to resume)
Then   re-zips ./yt_data.zip to include the distilled file.

The teacher sees both 512x288 thumbnails, both titles, the true winner, and the
true ratio. The target JSON is written as if it had been predicted blind:
pick == true winner, confidence in 0.65-0.92 (log-scaled by ratio), and a 1-2
sentence visual/title explanation that never mentions views, ratios, or the
revealed outcome.

Usage:
    .venv/bin/python distill_train.py
    .venv/bin/python distill_train.py --limit 3     # smoke test, no re-zip
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
import re
import sys
import zipfile
from typing import Any

import aiohttp
from dotenv import load_dotenv
from PIL import Image

import eval_blind as eb

TRAIN_PATH = os.path.join("data", "train.jsonl")
VAULT_PATH = os.path.join("data", "vault.jsonl")
OUT_PATH = os.path.join("data", "train_distilled.jsonl")
OUT_SWAPPED_PATH = os.path.join("data", "train_distilled_swapped.jsonl")
THUMB_DIR = os.path.join("data", "thumbs")
ZIP_PATH = "yt_data.zip"

TEACHER_ALIAS = "gpt-6-luna"
DEFAULT_CONCURRENCY = 6
MAX_ATTEMPTS = 3
CONF_MIN = 0.65
CONF_MAX = 0.92

FORBIDDEN = re.compile(
    r"\b(view counts?|views|view numbers?|ratios?|winner|revealed|ground truth|actual outcome)\b",
    re.IGNORECASE,
)


# --- A/B swap augmentation -------------------------------------------------

# Placeholders keep A->B and B->A from clobbering each other. They contain no
# standalone upper-case A/B token, so later rules cannot re-match them.
_SWAP_TOKEN_A = "\x00SWAP0\x00"
_SWAP_TOKEN_B = "\x00SWAP1\x00"
_SWAP_PLACEHOLDER = {"A": _SWAP_TOKEN_B, "B": _SWAP_TOKEN_A}

# "Option A", "Thumbnail B", "Title A", ... (also plural forms).
_NAMED_RE = re.compile(
    r"\b((?:Options?|Thumbnails?|Titles?|Versions?|Videos?|Sides?))"
    r"\s+([AB])\b"
)

# Possessives: "A's", "B's", "A’s", "B’s".
_POSSESSIVE_RE = re.compile(r"\b([AB])(['’]s)\b")

# Subject forms: "A pairs ...", "B’s ... is ...", "(A is ...". The lookahead
# requires a verb, so the English indefinite article "A vivid thumbnail" and
# "A clear hook" are left untouched.
_SUBJECT_VERBS = (
    r"(?:is|has|pairs|uses|feels|looks|wins|offers|shows|creates|gives|"
    r"combines|relies|targets|features|leans|delivers|promises|pulls|draws|"
    r"signals|presents|brings|leverages|taps|keeps|lacks|stands|makes|"
    r"focuses|highlights|frames|tells|reads|comes|goes|works|holds|gets|"
    r"takes|seems|appears|should|will|would|can|could|may|might)"
)
_SUBJECT_RE = re.compile(
    r"(^|[\s(;,—–-])([AB])(?=\s+" + _SUBJECT_VERBS + r"\b)"
)

# Object/comparison forms: "than B", "while A", "vs. B", "beats A", ...
_OBJECT_RE = re.compile(
    r"\b(than|while|whereas|versus|vs\.?|over|for|in|with|to|from|unlike|"
    r"beating|beats|beat|making)(\s+)([AB])\b(?![a-zA-Z])"
)


def swap_thought(text: str) -> str:
    """Swap A<->B option references without touching the article "A ".

    Applies the patterns through placeholders so the two directions never
    clobber each other, then restores the letters. Applying twice is an
    identity for text that only contains the handled reference forms.
    """
    if not isinstance(text, str):
        return text

    def _named(match: re.Match[str]) -> str:
        return match.group(1) + " " + _SWAP_PLACEHOLDER[match.group(2)]

    def _possessive(match: re.Match[str]) -> str:
        return _SWAP_PLACEHOLDER[match.group(1)] + match.group(2)

    def _subject(match: re.Match[str]) -> str:
        return match.group(1) + _SWAP_PLACEHOLDER[match.group(2)]

    def _object(match: re.Match[str]) -> str:
        return (
            match.group(1)
            + match.group(2)
            + _SWAP_PLACEHOLDER[match.group(3)]
        )

    swapped = _NAMED_RE.sub(_named, text)
    swapped = _POSSESSIVE_RE.sub(_possessive, swapped)
    swapped = _SUBJECT_RE.sub(_subject, swapped)
    swapped = _OBJECT_RE.sub(_object, swapped)
    return swapped.replace(_SWAP_TOKEN_A, "A").replace(_SWAP_TOKEN_B, "B")


def _flip_side(side: str | None) -> str | None:
    if side == "A":
        return "B"
    if side == "B":
        return "A"
    return side


def swap_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return an A/B-swapped copy of a distilled training record."""
    swapped = dict(record)
    swapped["pair_id"] = f"{record['pair_id']}_swap"
    swapped["title_a"] = record.get("title_b")
    swapped["title_b"] = record.get("title_a")
    swapped["thumb_a"] = record.get("thumb_b")
    swapped["thumb_b"] = record.get("thumb_a")
    swapped["views_a"] = record.get("views_b")
    swapped["views_b"] = record.get("views_a")
    swapped["winner"] = _flip_side(record.get("winner"))
    if "pick" in record:
        swapped["pick"] = _flip_side(record.get("pick"))
    if isinstance(record.get("thought"), str):
        swapped["thought"] = swap_thought(record["thought"])
    return swapped


# --- Thumbnail loading -----------------------------------------------------


def _is_dark_row(
    gray: Image.Image, y: int, dark_threshold: int, dark_fraction: float
) -> bool:
    """True when one row of a grayscale image is (almost) entirely dark."""
    row = gray.crop((0, y, gray.width, y + 1))
    histogram = row.histogram()
    dark = sum(histogram[: dark_threshold + 1])
    return dark >= dark_fraction * gray.width


def crop_letterbox(
    image: Image.Image,
    *,
    dark_threshold: int = 28,
    dark_fraction: float = 0.98,
) -> Image.Image:
    """Crop dark top/bottom bars from a 4:3 letterboxed thumbnail to 16:9.

    YouTube's hqdefault thumbnails are 480x360 with the 16:9 frame centred
    between two dark bars. If both bars are detected we crop them (and trim
    any remaining excess height to exactly 16:9, centred on the content). Any
    image that does not clearly carry top+bottom bars is returned unchanged.
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    if width <= 0 or height <= 0:
        return rgb

    target_ratio = 16 / 9
    # Only frames taller than 16:9 can be top/bottom letterboxed.
    if height <= (width / target_ratio) * 1.02:
        return rgb

    gray = rgb.convert("L")
    max_bar = int(height * 0.30)

    top = 0
    while top < max_bar and _is_dark_row(gray, top, dark_threshold, dark_fraction):
        top += 1
    bottom = 0
    while bottom < max_bar and _is_dark_row(
        gray, height - 1 - bottom, dark_threshold, dark_fraction
    ):
        bottom += 1

    # Require bars on both sides; a single dark edge is more likely content.
    if top < 2 or bottom < 2:
        return rgb

    content_top = top
    content_bottom = height - bottom
    content_height = content_bottom - content_top
    if content_height < int(height * 0.50):
        return rgb

    ideal_height = int(round(width / target_ratio))
    if content_height > ideal_height:
        # Trim any excess with a 16:9 crop centred on the detected content.
        center = (content_top + content_bottom) / 2
        new_top = int(round(center - ideal_height / 2))
        new_top = max(content_top, min(new_top, content_bottom - ideal_height))
        content_top = new_top
        content_bottom = new_top + ideal_height
    elif content_height < ideal_height:
        # A dark scene at the edge of the real frame can make a bar look
        # thicker than it is. Give rows back from the thicker side so the
        # result is still a clean 16:9 crop instead of an over-crop.
        shortfall = ideal_height - content_height
        sides = sorted(
            [("top", top), ("bottom", bottom)], key=lambda item: item[1], reverse=True
        )
        bars = {"top": top, "bottom": bottom}
        for name, _ in sides:
            give = min(shortfall, max(0, bars[name] - 2))
            bars[name] -= give
            shortfall -= give
            if shortfall <= 0:
                break
        content_top = bars["top"]
        content_bottom = height - bars["bottom"]

    return rgb.crop((0, content_top, width, content_bottom))


def encode_thumbnail(path: str) -> str:
    """Letterbox-crop, resize, and JPEG/base64-encode a thumbnail."""
    with Image.open(path) as image:
        cropped = crop_letterbox(image)
        resized = cropped.resize(eb.THUMB_SIZE, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        resized.save(buffer, "JPEG", quality=eb.JPEG_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


# --- Helpers ---------------------------------------------------------------


def read_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}; run scrape.py first.")
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def confidence_target(ratio: float) -> float:
    """Map 1x -> 0.65 and 50x+ -> 0.92 on a log scale."""
    ratio = max(float(ratio), 1.0)
    t = min(1.0, math.log(ratio) / math.log(50.0))
    return round(CONF_MIN + (CONF_MAX - CONF_MIN) * t, 2)


def content_key(record: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Stable identity for a pair independent of its current pair_id."""
    return (record.get("thumb_a"), record.get("thumb_b"), record.get("winner"))


def build_prompt(record: dict[str, Any]) -> str:
    winner = record["winner"]
    target = confidence_target(record["ratio"])
    return (
        "You are creating a supervised fine-tuning target for a blind YouTube A/B "
        "thumbnail model.\n"
        "You are shown Thumbnail A, Thumbnail B, and their titles.\n\n"
        f"Title A: {record['title_a']}\n"
        f"Title B: {record['title_b']}\n\n"
        f"True winner: Option {winner}\n"
        f"True view ratio (max/min): {float(record['ratio']):.1f}x\n\n"
        "Your answer must look like a genuine blind prediction. NEVER mention view "
        "counts, the ratio, the true winner, the ground truth, or that the outcome "
        "was revealed.\n"
        f"The 'pick' MUST be \"{winner}\".\n"
        f"The 'confidence' MUST be between {CONF_MIN:.2f} and {CONF_MAX:.2f}, "
        "calibrated so a larger ratio gets higher confidence. A good target is "
        f"{target:.2f}.\n"
        "The 'thought' must be 1-2 sharp sentences explaining the visual and title "
        "packaging difference that makes the pick win.\n\n"
        "Respond with ONLY one JSON object and no extra text:\n"
        '{"thought": "<1-2 sentences>", "pick": "A" or "B", '
        '"confidence": <0.65-0.92>}'
    )


def parse_target(text: str, winner: str) -> tuple[str, float] | None:
    parsed = eb.parse_blind(text)
    if parsed is None:
        return None
    if parsed["pick"] != winner:
        return None

    confidence = min(CONF_MAX, max(CONF_MIN, float(parsed["confidence"])))
    thought = parsed["thought"].strip()
    if not thought or FORBIDDEN.search(thought):
        return None
    return thought, round(confidence, 2)


def load_done(records_by_id: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Load valid, finished records from the output file (resume cache).

    Records are matched by ``pair_id`` first. If ``train.jsonl`` was rebuilt
    or re-indexed, we fall back to the content key ``(thumb_a, thumb_b,
    winner)`` and rewrite ``pair_id`` to the current training record, so an
    already-paid teacher label is never lost just because ids moved.
    """
    done: dict[str, dict[str, Any]] = {}
    if not os.path.exists(OUT_PATH):
        return done

    by_content: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    for truth in records_by_id.values():
        by_content.setdefault(content_key(truth), truth)

    with open(OUT_PATH, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            pair_id = record.get("pair_id")
            truth = records_by_id.get(pair_id)
            if truth is None:
                truth = by_content.get(content_key(record))
            if truth is None:
                continue

            # Canonicalise to the current train.jsonl pair_id (content match).
            pair_id = truth["pair_id"]

            thought = record.get("thought")
            pick = record.get("pick")
            try:
                confidence = float(record.get("confidence"))
            except (TypeError, ValueError):
                continue

            if pick != truth["winner"]:
                continue
            if not (CONF_MIN <= confidence <= CONF_MAX):
                continue
            if not isinstance(thought, str) or not thought.strip():
                continue
            if FORBIDDEN.search(thought):
                continue

            normalised = dict(record)
            normalised["pair_id"] = pair_id
            done[pair_id] = normalised
    return done


def rewrite_output(
    done: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    include_swaps: bool = False,
) -> None:
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for record in records:
            finished = done.get(record["pair_id"])
            if finished is None:
                continue
            handle.write(json.dumps(finished, ensure_ascii=False) + "\n")
            if include_swaps:
                swapped = swap_record(finished)
                handle.write(json.dumps(swapped, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT_PATH)


def export_swapped(
    done: dict[str, dict[str, Any]], records: list[dict[str, Any]]
) -> None:
    """Write original + A/B-swapped records to the augmentation file."""
    originals = [
        done[record["pair_id"]]
        for record in records
        if record["pair_id"] in done
    ]
    tmp = OUT_SWAPPED_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for original in originals:
            handle.write(json.dumps(original, ensure_ascii=False) + "\n")
            swapped = swap_record(original)
            handle.write(json.dumps(swapped, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT_SWAPPED_PATH)
    print(
        f"Exported {len(originals)} original + {len(originals)} swapped "
        f"= {len(originals) * 2} records -> {OUT_SWAPPED_PATH}"
    )


def rezip() -> None:
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in (TRAIN_PATH, VAULT_PATH, OUT_PATH):
            zf.write(path, arcname=path)
        for root, dirs, files in os.walk(THUMB_DIR):
            dirs[:] = [name for name in dirs if name != "__MACOSX"]
            for name in files:
                if name.endswith(".jpg") and name != ".DS_Store":
                    full = os.path.join(root, name)
                    zf.write(full, arcname=full)
    print(f"Re-zipped {ZIP_PATH} with {OUT_PATH}")


async def append_record(
    lock: asyncio.Lock, record: dict[str, Any]
) -> None:
    async with lock:
        with open(OUT_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Teacher calls ---------------------------------------------------------


async def resolve_teacher(
    session: aiohttp.ClientSession, api_key: str
) -> str:
    status, data = await eb.http_request(session, "GET", "/models", api_key)
    if status != 200:
        raise RuntimeError(f"GET /models failed ({status}): {str(data)[:500]}")

    if isinstance(data, dict):
        items = data.get("data") or data.get("models") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []

    model_ids = [
        item["id"] for item in items if isinstance(item, dict) and item.get("id")
    ]
    model_id = eb.match_model(TEACHER_ALIAS, model_ids)
    if not model_id:
        raise RuntimeError(
            f"Could not resolve {TEACHER_ALIAS!r}. Available: "
            + ", ".join(sorted(model_ids))
        )
    return model_id


async def distill_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    api_key: str,
    model_id: str,
    kind: str,
    record: dict[str, Any],
    done: dict[str, dict[str, Any]],
    cache_lock: asyncio.Lock,
    progress: dict[str, int],
    progress_lock: asyncio.Lock,
) -> dict[str, Any] | None:
    pair_id = record["pair_id"]
    if pair_id in done:
        return done[pair_id]

    prompt = build_prompt(record)
    b64_a = encode_thumbnail(record["thumb_a"])
    b64_b = encode_thumbnail(record["thumb_b"])
    last_error = ""

    async with semaphore:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                text, _endpoint = await eb.call_model(
                    session, api_key, kind, model_id, prompt, b64_a, b64_b
                )
            except eb.ApiError as exc:
                last_error = f"API: {exc}"
                await asyncio.sleep(1.5 * attempt)
                continue

            parsed = parse_target(text, record["winner"])
            if parsed is None:
                last_error = f"invalid target: {text[:200]!r}"
                await asyncio.sleep(1.0)
                continue

            thought, confidence = parsed
            distilled = dict(record)
            distilled.update(
                {
                    "thought": thought,
                    "pick": record["winner"],
                    "confidence": confidence,
                }
            )
            await append_record(cache_lock, distilled)
            done[pair_id] = distilled

            async with progress_lock:
                progress["done"] += 1
                if progress["done"] % 10 == 0:
                    print(
                        f"  distilled {progress['done']}/{progress['total']}",
                        file=sys.stderr,
                    )
            return distilled

    print(f"[{pair_id}] failed after {MAX_ATTEMPTS} attempts: {last_error}", file=sys.stderr)
    return None


# --- Entry point -----------------------------------------------------------


async def run(args: argparse.Namespace) -> int:
    load_dotenv(".env")
    api_key = os.getenv("OPENCODE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: OPENCODE_API_KEY is empty in .env", file=sys.stderr)
        return 2

    records = read_jsonl(TRAIN_PATH)
    if args.limit is not None:
        records = records[: max(0, args.limit)]
    if not records:
        print("No training pairs.", file=sys.stderr)
        return 2

    records_by_id = {record["pair_id"]: record for record in records}
    done = load_done(records_by_id)
    missing = [record for record in records if record["pair_id"] not in done]

    print(
        f"train pairs={len(records)} | cached={len(done)} | to distill={len(missing)}"
    )

    if missing:
        connector = aiohttp.TCPConnector(ssl=eb.ssl_context())
        async with aiohttp.ClientSession(connector=connector) as session:
            model_id = await resolve_teacher(session, api_key)
            kind = eb.primary_kind(TEACHER_ALIAS)
            print(f"Teacher: {model_id} via {eb.ENDPOINTS[kind]} (fallback enabled)")

            semaphore = asyncio.Semaphore(max(1, args.concurrency))
            cache_lock = asyncio.Lock()
            progress_lock = asyncio.Lock()
            progress = {"done": 0, "total": len(missing)}

            results = await asyncio.gather(
                *(
                    distill_one(
                        session,
                        semaphore,
                        api_key,
                        model_id,
                        kind,
                        record,
                        done,
                        cache_lock,
                        progress,
                        progress_lock,
                    )
                    for record in missing
                )
            )
        failures = sum(1 for result in results if result is None)
        if failures:
            print(f"{failures} pair(s) failed.", file=sys.stderr)

    rewrite_output(done, records, include_swaps=args.include_swaps)
    if args.export_swapped:
        export_swapped(done, records)
    missing_after = [record for record in records if record["pair_id"] not in done]

    if missing_after:
        print(
            f"Incomplete: {len(missing_after)} pair(s) missing. "
            f"Re-run to resume from {OUT_PATH}.",
            file=sys.stderr,
        )
        return 1

    if args.limit is not None:
        print("--limit was used; skipping re-zip.")
        return 0

    rezip()
    print(f"Done: {len(done)} distilled pairs -> {OUT_PATH}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distil GPT-6 Luna labels for distilled SFT"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="distill only the first N pairs (smoke test; does not re-zip)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="max in-flight teacher requests",
    )
    parser.add_argument(
        "--include-swaps",
        action="store_true",
        help=(
            "also write A/B-swapped records into train_distilled.jsonl "
            "(default: off, keeping it 1-to-1 with train.jsonl)"
        ),
    )
    parser.add_argument(
        "--export-swapped",
        "--write-swapped",
        dest="export_swapped",
        action="store_true",
        help=(
            "write originals + A/B-swaps to "
            f"{OUT_SWAPPED_PATH} and print a summary"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
