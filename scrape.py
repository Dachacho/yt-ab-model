#!/usr/bin/env python3
"""Phase 1 scraper for the YouTube A/B packaging dataset.

For every configured channel this script:
  * pulls the channel's /videos tab (so Shorts/Live are excluded) with yt-dlp,
  * drops the newest uploads whose view counts have not settled,
  * labels each remaining video BANGER / FLOP relative to the channel median,
  * pairs disjoint BANGER + FLOP videos per channel,
  * downloads and normalises both thumbnails with aiohttp + Pillow,
  * randomly places the BANGER on side A or B and writes train/vault JSONL.

By default the frozen benchmark vault (``data/vault.jsonl``) is loaded verbatim
and never rewritten, and any existing ``data/train.jsonl`` records are preserved
in order (including their ``pair_id`` values, so distilled targets stay valid).
Only freshly scraped, non-overlapping pairs are appended. Thumbnails are stored
as clean 16:9 frames: ``maxresdefault`` when available, otherwise ``hqdefault``
with the 4:3 black letterbox bars cropped away.

Run from the repository root:

    python scrape.py

Other useful modes:

    python scrape.py --recrop-thumbs     # fix letterboxing on existing thumbs only
    python scrape.py --reset-vault       # rebuild the vault (dangerous for benchmarks)
    python scrape.py --reset-train       # discard existing train records
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import io
import json
import os
import random
import re
import ssl
import statistics
import sys
from typing import Any

import aiohttp
import certifi
import yt_dlp
from PIL import Image, ImageStat

# --- Configuration ---------------------------------------------------------

CHANNELS = [
    # Original 10 channels.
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
    # Expansion: packaging-heavy channels across tech, commentary, video essays,
    # documentaries, finance/business, science, gaming/dev and storytelling.
    "https://www.youtube.com/@Veritasium/videos",
    "https://www.youtube.com/@kurzgesagt/videos",
    "https://www.youtube.com/@LEMMiNO/videos",
    "https://www.youtube.com/@johnnyharris/videos",
    "https://www.youtube.com/@MarkRober/videos",
    "https://www.youtube.com/@mkbhd/videos",
    "https://www.youtube.com/@Mrwhosetheboss/videos",
    "https://www.youtube.com/@ColdFusion/videos",
    "https://www.youtube.com/@Coffeezilla/videos",
    "https://www.youtube.com/@CleoAbram/videos",
    "https://www.youtube.com/@3blue1brown/videos",
    "https://www.youtube.com/@TwoMinutePapers/videos",
    "https://www.youtube.com/@FoldingIdeas/videos",
    "https://www.youtube.com/@EmpLemon/videos",
    "https://www.youtube.com/@JacobGeller/videos",
    "https://www.youtube.com/@RyanGeorge/videos",
    "https://www.youtube.com/@EddyBurback/videos",
    "https://www.youtube.com/@DannyGonzalez/videos",
    "https://www.youtube.com/@JarvisJohnson/videos",
    "https://www.youtube.com/@HalfasInteresting/videos",
    "https://www.youtube.com/@RealLifeLore/videos",
    "https://www.youtube.com/@Polymatter/videos",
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
MAX_PAIRS_PER_CHANNEL = 60

TRAIN_SIZE = 1000
VAULT_SIZE = 50          # requires 1050 total pairs; otherwise vault takes 50 and train the rest

THUMB_DIR = os.path.join("data", "thumbs")
TRAIN_PATH = os.path.join("data", "train.jsonl")
VAULT_PATH = os.path.join("data", "vault.jsonl")
THUMB_URL = "https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
MAXRES_URL = "https://i.ytimg.com/vi/{vid}/maxresdefault.jpg"

MAX_THUMB_WIDTH = 640
DARK_BAND_THRESHOLD = 18  # mean grayscale brightness below this counts as a bar
LETTERBOX_BAND_FRACTION = 0.12

DOWNLOAD_CONCURRENCY = 16
HTTP_TIMEOUT = aiohttp.ClientTimeout(total=30)

PAIR_ID_RE = re.compile(r"pair_(\d+)")


# --- CLI -------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line switches."""
    parser = argparse.ArgumentParser(
        description="Scrape YouTube A/B packaging pairs and refresh the dataset."
    )
    parser.add_argument(
        "--recrop-thumbs",
        action="store_true",
        help="crop letterbox bars from existing data/thumbs/*.jpg and exit (no scraping)",
    )
    parser.add_argument(
        "--freeze-vault",
        dest="freeze_vault",
        action="store_true",
        default=True,
        help="keep data/vault.jsonl verbatim and exclude its videos from train (default)",
    )
    parser.add_argument(
        "--reset-vault",
        dest="freeze_vault",
        action="store_false",
        help="allow rebuilding data/vault.jsonl from freshly scraped pairs",
    )
    parser.add_argument(
        "--keep-existing-train",
        dest="keep_existing_train",
        action="store_true",
        default=True,
        help="preserve existing data/train.jsonl records and pair_ids (default)",
    )
    parser.add_argument(
        "--reset-train",
        dest="keep_existing_train",
        action="store_false",
        help="discard existing data/train.jsonl records",
    )
    return parser.parse_args(argv)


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


# --- Thumbnail handling ----------------------------------------------------


def crop_letterbox(image: Image.Image) -> Image.Image:
    """Remove 4:3 black letterbox bars from a thumbnail.

    YouTube's ``hqdefault.jpg`` is 480x360 with ~45px black bars above and below
    the real 16:9 frame. If the image is taller than 16:9 and both the top and
    bottom 12% bands are dark, return a centred 16:9 crop. Otherwise return the
    image unchanged (including images that are already 16:9).
    """
    width, height = image.size
    target_h = round(width * 9 / 16)

    # Already 16:9 (or wider); nothing to do.
    if height <= target_h + 2:
        return image

    band = max(1, round(height * LETTERBOX_BAND_FRACTION))
    gray = image.convert("L")
    top_mean = ImageStat.Stat(gray.crop((0, 0, width, band))).mean[0]
    bottom_mean = ImageStat.Stat(
        gray.crop((0, height - band, width, height))
    ).mean[0]

    # Only crop when both bands look like solid letterbox bars.
    if top_mean >= DARK_BAND_THRESHOLD or bottom_mean >= DARK_BAND_THRESHOLD:
        return image

    top = (height - target_h) // 2
    return image.crop((0, top, width, top + target_h))


def recrop_existing_thumbs() -> None:
    """Crop letterbox bars in-place for every existing data/thumbs/*.jpg."""
    paths = sorted(glob.glob(os.path.join(THUMB_DIR, "*.jpg")))
    if not paths:
        print(f"No thumbnails found in {THUMB_DIR}.", file=sys.stderr)
        return

    cropped = 0
    skipped = 0
    failed = 0
    for path in paths:
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
            fixed = crop_letterbox(image)
            if fixed.size == image.size:
                skipped += 1
                continue
            fixed.save(path, "JPEG", quality=90)
            cropped += 1
        except Exception as exc:  # noqa: BLE001 - keep going across files
            failed += 1
            print(f"  ! recrop {path} failed: {exc}", file=sys.stderr)

    print(
        f"Recropped {cropped} thumbnails, skipped {skipped} already-16:9 files"
        f"{f', {failed} failed' if failed else ''}."
    )


def _decode_image(payload: bytes) -> Image.Image | None:
    """Decode image bytes into an RGB Pillow image, or None when invalid."""
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            return image.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        print(f"  ! thumbnail payload not a valid image: {exc}", file=sys.stderr)
        return None


async def _fetch(session: aiohttp.ClientSession, url: str) -> bytes | None:
    """GET a URL, returning bytes on HTTP 200 and None otherwise."""
    async with session.get(url, timeout=HTTP_TIMEOUT) as response:
        if response.status != 200:
            return None
        return await response.read()


async def download_thumbnail(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    video_id: str,
) -> bool:
    """Download one clean 16:9 thumbnail, normalise it to RGB JPEG, return success."""
    path = os.path.join(THUMB_DIR, f"{video_id}.jpg")
    if os.path.exists(path):
        return True

    async with semaphore:
        image: Image.Image | None = None

        # Prefer maxresdefault: already 16:9, no bars to remove.
        try:
            payload = await _fetch(session, MAXRES_URL.format(vid=video_id))
        except Exception as exc:  # noqa: BLE001 - fall back to hqdefault
            print(f"  ! maxres {video_id} failed: {exc}", file=sys.stderr)
            payload = None

        if payload is not None:
            candidate = _decode_image(payload)
            if candidate is not None and candidate.width > 320:
                if candidate.width > MAX_THUMB_WIDTH:
                    scale = MAX_THUMB_WIDTH / candidate.width
                    candidate = candidate.resize(
                        (MAX_THUMB_WIDTH, max(1, round(candidate.height * scale))),
                        Image.LANCZOS,
                    )
                image = candidate

        # Fall back to hqdefault and crop away the 4:3 letterbox bars.
        if image is None:
            try:
                payload = await _fetch(session, THUMB_URL.format(vid=video_id))
            except Exception as exc:  # noqa: BLE001
                print(f"  ! thumbnail {video_id} failed: {exc}", file=sys.stderr)
                return False
            if payload is None:
                return False
            image = _decode_image(payload)
            if image is None:
                return False
            image = crop_letterbox(image)

    try:
        image.save(path, "JPEG", quality=90)
    except Exception as exc:  # noqa: BLE001
        print(f"  ! thumbnail {video_id} could not be saved: {exc}", file=sys.stderr)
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


def load_jsonl(path: str) -> list[dict[str, Any]]:
    """Load JSONL records, skipping blank lines. Missing files yield []."""
    if not os.path.exists(path):
        return []
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def thumb_video_id(path: str) -> str:
    """Extract the YouTube video ID from a ``data/thumbs/<id>.jpg`` path."""
    return os.path.splitext(os.path.basename(path))[0]


def record_video_ids(record: dict[str, Any]) -> set[str]:
    """Return the video IDs referenced by a record's thumbnails."""
    ids: set[str] = set()
    for key in ("thumb_a", "thumb_b"):
        path = record.get(key)
        if path:
            ids.add(thumb_video_id(path))
    return ids


def highest_pair_index(records: list[dict[str, Any]]) -> int:
    """Return the highest numeric suffix among ``pair_NNNN`` ids, or -1."""
    highest = -1
    for record in records:
        match = PAIR_ID_RE.fullmatch(str(record.get("pair_id", "")))
        if match:
            highest = max(highest, int(match.group(1)))
    return highest


def assign_pair_ids(records: list[dict[str, Any]], start: int) -> int:
    """Assign sequential pair ids from ``start``; return the next index."""
    index = start
    for record in records:
        record["pair_id"] = f"pair_{index:04d}"
        index += 1
    return index


# --- Entry point -----------------------------------------------------------


def main() -> None:
    args = parse_args()

    if args.recrop_thumbs:
        recrop_existing_thumbs()
        return

    random.seed(42)
    os.makedirs(THUMB_DIR, exist_ok=True)

    # Load the frozen benchmark vault verbatim when present.
    vault_exists = os.path.exists(VAULT_PATH)
    vault_frozen = args.freeze_vault and vault_exists
    vault_records = load_jsonl(VAULT_PATH) if vault_frozen else []

    # Keep existing train records (and their pair ids) unless explicitly reset.
    existing_train = load_jsonl(TRAIN_PATH) if args.keep_existing_train else []

    reserved_ids: set[str] = set()
    for record in vault_records:
        reserved_ids |= record_video_ids(record)
    for record in existing_train:
        reserved_ids |= record_video_ids(record)

    if vault_frozen:
        print(
            f"Vault frozen: keeping {len(vault_records)} records verbatim from {VAULT_PATH}.",
            file=sys.stderr,
        )
    if existing_train:
        print(
            f"Keeping {len(existing_train)} existing train records from {TRAIN_PATH}.",
            file=sys.stderr,
        )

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
        print("No pairs could be built; aborting without touching data files.", file=sys.stderr)
        return

    video_ids = sorted(
        {pair["banger"]["id"] for pair in raw_pairs}
        | {pair["flop"]["id"] for pair in raw_pairs}
    )
    print(f"Downloading {len(video_ids)} thumbnails ...", file=sys.stderr)
    downloaded = asyncio.run(download_all(video_ids))
    print(f"{len(downloaded)}/{len(video_ids)} thumbnails downloaded.", file=sys.stderr)

    new_records: list[dict[str, Any]] = []
    for pair in raw_pairs:
        banger_id = pair["banger"]["id"]
        flop_id = pair["flop"]["id"]
        if banger_id in reserved_ids or flop_id in reserved_ids:
            continue  # never reuse a frozen-vault or existing-train video
        if banger_id in downloaded and flop_id in downloaded:
            new_records.append(make_record(pair))

    if not new_records and not existing_train:
        print("No fresh non-overlapping pairs; aborting.", file=sys.stderr)
        return

    random.shuffle(new_records)

    # Existing records stay first and in order; only new pairs fill the rest.
    existing_train = existing_train[:TRAIN_SIZE]
    train_slots = max(0, TRAIN_SIZE - len(existing_train))
    new_train = new_records[:train_slots]
    leftover = new_records[train_slots:]

    next_index = highest_pair_index(existing_train + vault_records) + 1
    next_index = assign_pair_ids(new_train, next_index)

    # Rebuild the vault only when it is missing or explicitly reset.
    new_vault: list[dict[str, Any]] = []
    if not vault_frozen:
        new_vault = leftover[:VAULT_SIZE]
        assign_pair_ids(new_vault, next_index)
        vault_records = new_vault

    train = existing_train + new_train
    if not train:
        print("Train set would be empty; leaving files untouched.", file=sys.stderr)
        return

    if new_train or not os.path.exists(TRAIN_PATH):
        write_jsonl(TRAIN_PATH, train)
        train_status = "wrote"
    else:
        train_status = "left untouched (no new pairs)"

    if vault_frozen:
        vault_status = "frozen (verbatim)"
    elif new_vault:
        write_jsonl(VAULT_PATH, new_vault)
        vault_status = "rebuilt"
    else:
        vault_status = "left untouched (no new vault pairs)"

    print(
        f"\nTrain {train_status}: {len(train)} pairs ({len(existing_train)} kept + "
        f"{len(new_train)} new). Vault {vault_status}: {len(vault_records)} pairs."
    )


if __name__ == "__main__":
    main()
