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
import json
import math
import os
import re
import sys
import zipfile
from typing import Any

import aiohttp
from dotenv import load_dotenv

import eval_blind as eb

TRAIN_PATH = os.path.join("data", "train.jsonl")
VAULT_PATH = os.path.join("data", "vault.jsonl")
OUT_PATH = os.path.join("data", "train_distilled.jsonl")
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
    """Load valid, finished records from the output file (resume cache)."""
    done: dict[str, dict[str, Any]] = {}
    if not os.path.exists(OUT_PATH):
        return done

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
                continue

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

            done[pair_id] = record
    return done


def rewrite_output(
    done: dict[str, dict[str, Any]], records: list[dict[str, Any]]
) -> None:
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for record in records:
            finished = done.get(record["pair_id"])
            if finished is not None:
                handle.write(json.dumps(finished, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT_PATH)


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
    b64_a = eb.encode_thumbnail(record["thumb_a"])
    b64_b = eb.encode_thumbnail(record["thumb_b"])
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

    rewrite_output(done, records)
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
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
