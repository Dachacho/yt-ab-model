#!/usr/bin/env python3
"""Phase 1 scraper for the YouTube A/B packaging dataset.

For every configured channel this script:
  * pulls the channel's /videos tab (so Shorts/Live are excluded) with yt-dlp,
  * drops the newest uploads whose view counts have not settled,
  * labels each remaining video BANGER / FLOP relative to the channel median,
  * pairs disjoint BANGER + FLOP videos per channel,
  * downloads and normalises both thumbnails with aiohttp + Pillow,
  * randomly places the BANGER on side A or B and writes train/vault JSONL.

Run from the repository root:

    python scrape.py
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import random
import ssl
import statistics
import sys
from typing import Any

import aiohttp
import certifi
import yt_dlp
from PIL import Image

# --- Configuration ---------------------------------------------------------

CHANNELS = [
    "https://www.youtube.com/@Fireship/videos",
    "https://www.youtube.com/@SunnyV2/videos",
    "https://www.youtube.com/@MagnatesMedia/videos",
    "https://www.youtube.com/@PatrickCc/videos",
    "https://www.youtube.com/@Noodle/videos",
    "https://www.youtube.com/@t3dotgg/videos",
    "https://www.youtube.com/@SebastianLague/videos",
    "https://www.youtube.com/@fern-tv/videos",
    "https://www.youtube.com/@DrewGooden/videos",
    "https://www.youtube.com/@Wendoverproductions/videos",
]

YDL_OPTS: dict[str, Any] = {
    "extract_flat": "in_playlist",
    "playlistend": 300,
    "quiet": True,
    "ignoreerrors": True,
}

SKIP_NEWEST = 6          # newest uploads are still accumulating views
MIN_DURATION = 65        # seconds; ignore anything shorter when duration is known
BANGER_FACTOR = 2.5
FLOP_FACTOR = 0.4
MAX_PAIRS_PER_CHANNEL = 45

TRAIN_SIZE = 400
VAULT_SIZE = 50          # requires 450 total pairs; otherwise vault takes 50 and train the rest

THUMB_DIR = os.path.join("data", "thumbs")
TRAIN_PATH = os.path.join("data", "train.jsonl")
VAULT_PATH = os.path.join("data", "vault.jsonl")
THUMB_URL = "https://i.ytimg.com/vi/{vid}/hqdefault.jpg"

DOWNLOAD_CONCURRENCY = 16
HTTP_TIMEOUT = aiohttp.ClientTimeout(total=30)


# --- yt-dlp helpers --------------------------------------------------------


def channel_handle(url: str) -> str:
    """Return a short channel handle such as ``Fireship`` from a channel URL."""
    return url.split("@", 1)[1].split("/", 1)[0]


def fetch_entries(url: str) -> list[dict[str, Any]]:
    """Fetch the flat playlist entries for a channel /videos tab."""
    with yt_dlp.YoutubeDL(YDL_OPTS) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        return []
    entries = info.get("entries") or []
    return [entry for entry in entries if entry]


def usable_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the newest uploads and any entry that cannot be labelled."""
    usable: list[dict[str, Any]] = []
    for entry in entries[SKIP_NEWEST:]:
        video_id = entry.get("id")
        title = entry.get("title")
        views = entry.get("view_count")

        if not video_id or not title or views is None:
            continue

        try:
            views = int(views)
        except (TypeError, ValueError):
            continue

        duration = entry.get("duration")
        if duration is not None and duration < MIN_DURATION:
            continue

        usable.append(
            {
                "id": video_id,
                "title": title,
                "views": views,
                "duration": duration,
            }
        )
    return usable


def classify(
    entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Split entries into BANGER / FLOP lists using the channel view median."""
    if not entries:
        return [], [], 0.0

    median_views = statistics.median(entry["views"] for entry in entries)
    bangers = [
        entry for entry in entries if entry["views"] >= BANGER_FACTOR * median_views
    ]
    flops = [
        entry for entry in entries if entry["views"] <= FLOP_FACTOR * median_views
    ]
    return bangers, flops, median_views


def build_pairs(
    handle: str,
    bangers: list[dict[str, Any]],
    flops: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Randomly pair disjoint BANGER + FLOP videos, never reusing a video."""
    count = min(len(bangers), len(flops), MAX_PAIRS_PER_CHANNEL)
    if count == 0:
        return []

    sampled_bangers = random.sample(bangers, count)
    sampled_flops = random.sample(flops, count)
    return [
        {"channel": handle, "banger": banger, "flop": flop}
        for banger, flop in zip(sampled_bangers, sampled_flops)
    ]


# --- Thumbnail download ----------------------------------------------------


async def download_thumbnail(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    video_id: str,
) -> bool:
    """Download one hqdefault thumbnail, normalise it to RGB JPEG, return success."""
    path = os.path.join(THUMB_DIR, f"{video_id}.jpg")
    if os.path.exists(path):
        return True

    async with semaphore:
        try:
            async with session.get(
                THUMB_URL.format(vid=video_id), timeout=HTTP_TIMEOUT
            ) as response:
                if response.status != 200:
                    return False
                payload = await response.read()
        except Exception as exc:  # noqa: BLE001 - a single failure must not abort the run
            print(f"  ! thumbnail {video_id} failed: {exc}", file=sys.stderr)
            return False

    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.convert("RGB").save(path, "JPEG", quality=90)
    except Exception as exc:  # noqa: BLE001
        print(f"  ! thumbnail {video_id} not a valid image: {exc}", file=sys.stderr)
        return False
    return True


async def download_all(video_ids: list[str]) -> set[str]:
    """Download every thumbnail concurrently; return the set that succeeded."""
    os.makedirs(THUMB_DIR, exist_ok=True)
    semaphore = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; yt-ab-model/1.0)"}
    # The venv's Python has no usable system CA bundle, so use certifi's roots.
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_context)

    async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
        results = await asyncio.gather(
            *(download_thumbnail(session, semaphore, vid) for vid in video_ids)
        )

    return {vid for vid, ok in zip(video_ids, results) if ok}


# --- Record assembly -------------------------------------------------------


def make_record(pair: dict[str, Any]) -> dict[str, Any]:
    """Place the BANGER on a random side and build one JSONL record."""
    banger = pair["banger"]
    flop = pair["flop"]

    banger_is_a = random.random() < 0.5
    if banger_is_a:
        side_a, side_b = banger, flop
        winner = "A"
    else:
        side_a, side_b = flop, banger
        winner = "B"

    views_a = side_a["views"]
    views_b = side_b["views"]
    ratio = max(views_a, views_b) / max(1, min(views_a, views_b))

    return {
        "pair_id": None,  # filled in after shuffling
        "channel": pair["channel"],
        "title_a": side_a["title"],
        "thumb_a": f"data/thumbs/{side_a['id']}.jpg",
        "title_b": side_b["title"],
        "thumb_b": f"data/thumbs/{side_b['id']}.jpg",
        "winner": winner,
        "views_a": views_a,
        "views_b": views_b,
        "ratio": ratio,
    }


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Entry point -----------------------------------------------------------


def main() -> None:
    random.seed(42)
    os.makedirs(THUMB_DIR, exist_ok=True)

    raw_pairs: list[dict[str, Any]] = []

    for url in CHANNELS:
        handle = channel_handle(url)
        print(f"[{handle}] fetching {url}", file=sys.stderr)
        try:
            entries = usable_entries(fetch_entries(url))
        except Exception as exc:  # noqa: BLE001 - keep going across channels
            print(f"[{handle}] fetch failed: {exc}", file=sys.stderr)
            continue

        bangers, flops, median = classify(entries)
        pairs = build_pairs(handle, bangers, flops)
        raw_pairs.extend(pairs)
        print(
            f"[{handle}] {len(entries)} usable | median {median:,.0f} views | "
            f"{len(bangers)} bangers, {len(flops)} flops -> {len(pairs)} pairs",
            file=sys.stderr,
        )

    if not raw_pairs:
        print("No pairs could be built; aborting.", file=sys.stderr)
        return

    video_ids = sorted(
        {pair["banger"]["id"] for pair in raw_pairs}
        | {pair["flop"]["id"] for pair in raw_pairs}
    )
    print(f"Downloading {len(video_ids)} thumbnails ...", file=sys.stderr)
    downloaded = asyncio.run(download_all(video_ids))
    print(f"{len(downloaded)}/{len(video_ids)} thumbnails downloaded.", file=sys.stderr)

    records: list[dict[str, Any]] = []
    for pair in raw_pairs:
        if pair["banger"]["id"] in downloaded and pair["flop"]["id"] in downloaded:
            records.append(make_record(pair))

    if not records:
        print("Every pair had a missing thumbnail; aborting.", file=sys.stderr)
        return

    random.shuffle(records)
    for index, record in enumerate(records):
        record["pair_id"] = f"pair_{index:04d}"

    total = len(records)
    if total >= TRAIN_SIZE + VAULT_SIZE:
        train, vault = records[:TRAIN_SIZE], records[TRAIN_SIZE : TRAIN_SIZE + VAULT_SIZE]
    else:
        vault_count = min(VAULT_SIZE, total)
        train = records[: total - vault_count]
        vault = records[total - vault_count :]

    write_jsonl(TRAIN_PATH, train)
    write_jsonl(VAULT_PATH, vault)

    print(
        f"\nWrote {len(train)} pairs to {TRAIN_PATH} and "
        f"{len(vault)} pairs to {VAULT_PATH} (from {total} valid pairs)."
    )


if __name__ == "__main__":
    main()
