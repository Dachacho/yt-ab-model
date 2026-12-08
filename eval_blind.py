#!/usr/bin/env python3
"""Blind A/B thumbnail benchmark on OpenCode Go.

Usage:
    .venv/bin/python eval_blind.py
    .venv/bin/python eval_blind.py --limit 3      # quick smoke test

Flow:
  1. Load OPENCODE_API_KEY from .env (base URL https://opencode.ai/zen/go/v1).
  2. Resolve the exact model IDs for the configured aliases via GET /v1/models.
  3. Show each vault pair (titles + 512x288 JPEG thumbnails only) to each model.
  4. Parse strict JSON, cache answers in ./data/eval_cache.jsonl, score, and
     write ./data/eval_results.json.

Routing (by model alias):
  qwen*   -> /v1/chat/completions
  gpt*    -> /v1/responses
  claude* -> /v1/messages   (falls back to /v1/chat/completions on 400/404)
  subq*   -> /v1/chat/completions   (free vision model on Go)

Brier score here is the confidence calibration error for the chosen side:
    mean((confidence - correct)^2)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import secrets
import ssl
import sys
import time
from typing import Any

import aiohttp
import certifi
from dotenv import load_dotenv
from PIL import Image

BASE_URL = "https://opencode.ai/zen/go/v1"
USER_AGENT = "opencode/2.4.2"
VAULT_PATH = os.path.join("data", "vault.jsonl")
CACHE_PATH = os.path.join("data", "eval_cache.jsonl")
RESULTS_PATH = os.path.join("data", "eval_results.json")

THUMB_SIZE = (512, 288)
JPEG_QUALITY = 85
DEFAULT_CONCURRENCY = 6
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=120)
MAX_HTTP_ATTEMPTS = 3
MAX_PARSE_ATTEMPTS = 2

ALIASES = [
    "qwen3.8-flash",
    "gpt-6-luna",
    "claude-haiku-5-5",
    "subq-savant-1.4-free",  # free on Go and vision-capable
]
FREE_ALIASES = {"subq-savant-1.4-free"}
ENDPOINTS = {
    "chat": "/chat/completions",
    "responses": "/responses",
    "messages": "/messages",
}

SESSION_ID = "ses_" + secrets.token_hex(16)


class ApiError(RuntimeError):
    """Raised when a model call cannot produce a usable answer."""


# --- HTTP ------------------------------------------------------------------


def request_headers(
    api_key: str, with_content_type: bool = False, anthropic: bool = False
) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": USER_AGENT,
        "x-opencode-session": SESSION_ID,
        "Accept": "application/json",
    }
    if anthropic:
        # The Go gateway's native Anthropic route authenticates with x-api-key.
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    if with_content_type:
        headers["Content-Type"] = "application/json"
    return headers


def ssl_context() -> ssl.SSLContext:
    # The venv has no system CA bundle; certifi supplies the roots.
    return ssl.create_default_context(cafile=certifi.where())


async def http_request(
    session: aiohttp.ClientSession,
    method: str,
    path: str,
    api_key: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    """Perform one request with retries on throttling / server errors."""
    url = f"{BASE_URL}{path}"
    headers = request_headers(
        api_key,
        with_content_type=payload is not None,
        anthropic=path.endswith("/messages"),
    )

    for attempt in range(1, MAX_HTTP_ATTEMPTS + 1):
        try:
            kwargs: dict[str, Any] = {"headers": headers, "timeout": REQUEST_TIMEOUT}
            if payload is not None:
                kwargs["json"] = payload
            async with session.request(method, url, **kwargs) as response:
                raw = await response.text()
                if response.status == 200:
                    try:
                        return 200, json.loads(raw)
                    except json.JSONDecodeError:
                        return 200, raw
                if response.status in (429, 500, 502, 503, 504) and attempt < MAX_HTTP_ATTEMPTS:
                    await asyncio.sleep(1.5**attempt)
                    continue
                return response.status, raw
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            if attempt < MAX_HTTP_ATTEMPTS:
                await asyncio.sleep(1.5**attempt)
                continue
            return 0, f"network error: {exc}"
    return 0, "exhausted retries"


# --- Model resolution ------------------------------------------------------


def _normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def match_model(alias: str, model_ids: list[str]) -> str | None:
    """Find the best concrete ID for an alias: exact, then prefix, then substring."""
    if alias in model_ids:
        return alias

    target = _normalise(alias)
    exact = [mid for mid in model_ids if _normalise(mid) == target]
    if exact:
        return min(exact, key=len)

    prefixed = [mid for mid in model_ids if _normalise(mid).startswith(target)]
    if prefixed:
        return min(prefixed, key=len)

    contained = [mid for mid in model_ids if target in _normalise(mid)]
    if contained:
        return min(contained, key=len)
    return None


async def resolve_model_ids(
    session: aiohttp.ClientSession, api_key: str
) -> tuple[dict[str, str], list[str]]:
    status, data = await http_request(session, "GET", "/models", api_key)
    if status != 200:
        raise ApiError(f"GET /models failed ({status}): {str(data)[:500]}")

    if isinstance(data, dict):
        items = data.get("data") or data.get("models") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []

    model_ids = [
        item["id"] for item in items if isinstance(item, dict) and item.get("id")
    ]
    if not model_ids:
        raise ApiError(f"GET /models returned no model IDs: {str(data)[:300]}")

    resolved: dict[str, str] = {}
    for alias in ALIASES:
        found = match_model(alias, model_ids)
        if not found:
            raise ApiError(
                f"Could not resolve alias {alias!r}. Available IDs: "
                + ", ".join(sorted(model_ids))
            )
        resolved[alias] = found
    return resolved, sorted(model_ids)


# --- Prompt / payloads -----------------------------------------------------


def primary_kind(alias: str) -> str:
    alias = alias.lower()
    if alias.startswith("qwen"):
        return "chat"
    if alias.startswith("gpt"):
        return "responses"
    if alias.startswith("claude"):
        return "messages"
    return "chat"


def build_prompt(title_a: str, title_b: str) -> str:
    return (
        "You are an expert YouTube packaging analyst. Two versions of the same "
        "video are shown.\n"
        "Option A is the first image with Title A. Option B is the second image "
        "with Title B.\n\n"
        f"Title A: {title_a}\n"
        f"Title B: {title_b}\n\n"
        "Decide which option (A or B) would earn more views, judging only from "
        "the thumbnail and title.\n"
        "Respond with ONLY one JSON object and no extra text, using exactly:\n"
        '{"thought": "<brief reasoning>", "pick": "A" or "B", '
        '"confidence": <number between 0.50 and 1.00>}\n'
        "Do not use markdown fences or extra keys."
    )


def build_request(
    kind: str, model_id: str, prompt: str, b64_a: str, b64_b: str
) -> tuple[str, dict[str, Any]]:
    data_a = f"data:image/jpeg;base64,{b64_a}"
    data_b = f"data:image/jpeg;base64,{b64_b}"

    if kind == "chat":
        payload = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_a}},
                        {"type": "image_url", "image_url": {"url": data_b}},
                    ],
                }
            ],
            "max_tokens": 800,
        }
        return ENDPOINTS["chat"], payload

    if kind == "responses":
        payload = {
            "model": model_id,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": data_a},
                        {"type": "input_image", "image_url": data_b},
                    ],
                }
            ],
            "max_output_tokens": 800,
        }
        return ENDPOINTS["responses"], payload

    payload = {
        "model": model_id,
        "max_tokens": 800,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64_a,
                        },
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64_b,
                        },
                    },
                ],
            }
        ],
    }
    return ENDPOINTS["messages"], payload


# --- Response parsing ------------------------------------------------------


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def extract_text(kind: str, data: Any) -> str:
    if not isinstance(data, dict):
        return ""

    if kind == "chat":
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            return content_to_text(choices[0].get("message", {}).get("content"))
        return ""

    if kind == "responses":
        if isinstance(data.get("output_text"), str):
            return data["output_text"]
        parts = []
        for item in data.get("output") or []:
            if isinstance(item, dict):
                parts.append(content_to_text(item.get("content")))
        return "".join(parts)

    if kind == "messages":
        return "".join(
            block.get("text", "")
            for block in data.get("content") or []
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def parse_blind(text: str) -> dict[str, Any] | None:
    """Extract and validate the strict JSON object from a model response."""
    if not text:
        return None

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None

    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    pick = str(obj.get("pick", "")).strip().upper()
    if pick not in ("A", "B"):
        return None

    try:
        confidence = float(obj.get("confidence"))
    except (TypeError, ValueError):
        return None
    confidence = max(0.50, min(1.00, confidence))

    thought = obj.get("thought", "")
    if not isinstance(thought, str):
        thought = str(thought)

    return {"thought": thought, "pick": pick, "confidence": confidence}


# --- Thumbnails ------------------------------------------------------------


def encode_thumbnail(path: str) -> str:
    with Image.open(path) as image:
        resized = image.convert("RGB").resize(THUMB_SIZE, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        resized.save(buffer, "JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


# --- Caching ---------------------------------------------------------------


def cache_key(alias: str, pair_id: str) -> str:
    return f"{alias}|{pair_id}"


def load_cache() -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not os.path.exists(CACHE_PATH):
        return cache
    with open(CACHE_PATH, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            alias = record.get("alias")
            pair_id = record.get("pair_id")
            if alias and pair_id and record.get("pick") in ("A", "B"):
                cache[cache_key(alias, pair_id)] = record
    return cache


async def append_cache(
    lock: asyncio.Lock, record: dict[str, Any]
) -> None:
    async with lock:
        with open(CACHE_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def rewrite_cache(cache: dict[str, dict[str, Any]]) -> None:
    with open(CACHE_PATH, "w", encoding="utf-8") as handle:
        for record in sorted(
            cache.values(), key=lambda item: (item["alias"], item["pair_id"])
        ):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Evaluation ------------------------------------------------------------


async def call_model(
    session: aiohttp.ClientSession,
    api_key: str,
    kind: str,
    model_id: str,
    prompt: str,
    b64_a: str,
    b64_b: str,
) -> tuple[str, str]:
    path, payload = build_request(kind, model_id, prompt, b64_a, b64_b)
    status, data = await http_request(session, "POST", path, api_key, payload)

    if status in (400, 404) and kind != "chat":
        fallback_path, fallback_payload = build_request(
            "chat", model_id, prompt, b64_a, b64_b
        )
        fallback_status, fallback_data = await http_request(
            session, "POST", fallback_path, api_key, fallback_payload
        )
        if fallback_status == 200:
            return extract_text("chat", fallback_data), fallback_path
        raise ApiError(
            f"{path} -> {status}; fallback {fallback_path} -> {fallback_status}: "
            f"{str(fallback_data)[:200]}"
        )

    if status != 200:
        raise ApiError(f"{path} -> {status}: {str(data)[:300]}")
    return extract_text(kind, data), path


async def evaluate_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    api_key: str,
    alias: str,
    model_id: str,
    kind: str,
    pair: dict[str, Any],
    image_pair: tuple[str, str],
    cache: dict[str, dict[str, Any]],
    cache_lock: asyncio.Lock,
) -> dict[str, Any]:
    key = cache_key(alias, pair["pair_id"])
    if key in cache:
        return {**cache[key], "winner": pair["winner"], "cached": True}

    prompt = build_prompt(pair["title_a"], pair["title_b"])
    b64_a, b64_b = image_pair
    last_error = ""

    async with semaphore:
        for attempt in range(MAX_PARSE_ATTEMPTS):
            attempt_prompt = prompt
            if attempt:
                attempt_prompt += "\n\nReturn ONLY the JSON object, nothing else."
            try:
                text, endpoint = await call_model(
                    session, api_key, kind, model_id, attempt_prompt, b64_a, b64_b
                )
            except ApiError as exc:
                last_error = str(exc)
                if attempt + 1 < MAX_PARSE_ATTEMPTS:
                    await asyncio.sleep(1.0)
                    continue
                break

            parsed = parse_blind(text)
            if parsed is None:
                last_error = f"invalid JSON response: {text[:200]!r}"
                if attempt + 1 < MAX_PARSE_ATTEMPTS:
                    await asyncio.sleep(0.5)
                    continue
                break

            record = {
                "alias": alias,
                "model_id": model_id,
                "pair_id": pair["pair_id"],
                "pick": parsed["pick"],
                "confidence": parsed["confidence"],
                "thought": parsed["thought"],
                "endpoint": endpoint,
            }
            cache[key] = record
            await append_cache(cache_lock, record)
            return {**record, "winner": pair["winner"], "cached": False}

    return {"alias": alias, "pair_id": pair["pair_id"], "error": last_error}


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"accuracy": None, "brier": None, "n": 0}
    correct = sum(1 for record in records if record["pick"] == record["winner"])
    brier = (
        sum(
            (record["confidence"] - (1.0 if record["pick"] == record["winner"] else 0.0))
            ** 2
            for record in records
        )
        / n
    )
    return {"accuracy": correct / n, "brier": brier, "n": n}


# --- Output ----------------------------------------------------------------


def print_leaderboard(model_rows: list[dict[str, Any]]) -> None:
    print("\nLeaderboard")
    print("-" * 88)
    print(
        f"{'#':<3}{'Model':<30}{'Free':<6}{'Endpoint':<22}"
        f"{'Acc':>7}{'Brier':>8}{'N':>5}{'Err':>5}"
    )
    print("-" * 88)
    for rank, row in enumerate(model_rows, 1):
        metrics = row["metrics"]
        accuracy = "--" if metrics["accuracy"] is None else f"{metrics['accuracy'] * 100:5.1f}%"
        brier = "--" if metrics["brier"] is None else f"{metrics['brier']:.4f}"
        print(
            f"{rank:<3}{row['alias']:<30}{'yes' if row.get('free') else '-':<6}"
            f"{row['endpoint']:<22}"
            f"{accuracy:>7}{brier:>8}{metrics['n']:>5}{row['errors']:>5}"
        )
    print("-" * 88)


def load_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}; run scrape.py first.")
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# --- Main ------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blind A/B thumbnail benchmark")
    parser.add_argument(
        "--limit", type=int, default=None, help="evaluate only the first N pairs"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="max in-flight model requests",
    )
    return parser.parse_args()


async def run(args: argparse.Namespace) -> int:
    load_dotenv()
    api_key = os.getenv("OPENCODE_API_KEY", "").strip()
    if not api_key:
        print(
            "ERROR: OPENCODE_API_KEY is empty. Add it to .env, e.g.\n"
            "  OPENCODE_API_KEY=your-key-here",
            file=sys.stderr,
        )
        return 2

    pairs = load_jsonl(VAULT_PATH)
    if args.limit is not None:
        pairs = pairs[: max(0, args.limit)]
    if not pairs:
        print("No vault pairs to evaluate.", file=sys.stderr)
        return 2

    print(f"Session: {SESSION_ID}")
    print(f"Vault pairs: {len(pairs)}")

    print("Encoding thumbnails ...")
    images: dict[str, tuple[str, str]] = {}
    for pair in pairs:
        for field in ("thumb_a", "thumb_b"):
            if not os.path.exists(pair[field]):
                raise SystemExit(f"Missing thumbnail: {pair[field]}")
        images[pair["pair_id"]] = (
            encode_thumbnail(pair["thumb_a"]),
            encode_thumbnail(pair["thumb_b"]),
        )

    cache = load_cache()
    cache_lock = asyncio.Lock()
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    connector = aiohttp.TCPConnector(ssl=ssl_context())

    async with aiohttp.ClientSession(connector=connector) as session:
        resolved, available = await resolve_model_ids(session, api_key)
        print("\nResolved models:")
        for alias in ALIASES:
            print(
                f"  {alias:<22} -> {resolved[alias]:<40} "
                f"{ENDPOINTS[primary_kind(alias)]}"
            )

        cache_hits = sum(
            1
            for pair in pairs
            for alias in ALIASES
            if cache_key(alias, pair["pair_id"]) in cache
        )
        total = len(pairs) * len(ALIASES)
        print(f"\nEvaluating {total} calls ({cache_hits} cached) ...")

        tasks = [
            evaluate_one(
                session,
                semaphore,
                api_key,
                alias,
                resolved[alias],
                primary_kind(alias),
                pair,
                images[pair["pair_id"]],
                cache,
                cache_lock,
            )
            for pair in pairs
            for alias in ALIASES
        ]
        results = await asyncio.gather(*tasks)

    rewrite_cache(cache)

    by_alias: dict[str, list[dict[str, Any]]] = {alias: [] for alias in ALIASES}
    errors: dict[str, list[dict[str, Any]]] = {alias: [] for alias in ALIASES}
    for record in results:
        if "error" in record:
            errors[record["alias"]].append(record)
        else:
            by_alias[record["alias"]].append(record)

    model_rows = []
    for alias in ALIASES:
        model_rows.append(
            {
                "alias": alias,
                "model_id": resolved[alias],
                "endpoint": ENDPOINTS[primary_kind(alias)],
                "metrics": compute_metrics(by_alias[alias]),
                "errors": len(errors[alias]),
                "free": alias in FREE_ALIASES,
            }
        )

    def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        metrics = row["metrics"]
        return (
            metrics["accuracy"] is None,
            -(metrics["accuracy"] or 0.0),
            metrics["brier"] if metrics["brier"] is not None else 9.0,
        )

    model_rows.sort(key=sort_key)
    print_leaderboard(model_rows)

    predictions = [record for record in results if "error" not in record]
    error_records = [record for record in results if "error" in record]

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": BASE_URL,
        "session_id": SESSION_ID,
        "vault_pairs": len(load_jsonl(VAULT_PATH)),
        "evaluated_pairs": len(pairs),
        "models": model_rows,
        "predictions": predictions,
        "errors": error_records,
        "brier_definition": "mean((confidence - correct)^2) for the chosen side",
    }
    os.makedirs("data", exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"\nWrote {RESULTS_PATH}")
    if error_records:
        print(
            f"{len(error_records)} call(s) failed; see the errors array in "
            f"{RESULTS_PATH}.",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> int:
    args = parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
