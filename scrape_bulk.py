#!/usr/bin/env python3
"""Bulk, age-matched, resumable YouTube A/B packaging scraper.

This is the scale-up companion to ``scrape.py``.  It keeps the same frozen-vault
and thumbnail conventions but targets 5,000+ clean training pairs at zero API
cost:

  * ~97 packaging-heavy English channels are fetched with yt-dlp (flat
    ``/videos`` extraction, newest-to-oldest).
  * The newest six uploads and Shorts are skipped, then each remaining video is
    labelled BANGER / FLOP against a *local rolling view median* instead of the
    whole-channel median.  This removes channel-growth bias.
  * Pairs are only formed between BANGER and FLOP videos whose recency ranks are
    close (``abs(pos_banger - pos_flop) <= MAX_POS_GAP``) and whose view ratio is
    at least 3x, so a four-year-old banger is never paired with a two-month-old
    flop.
  * Per-channel metadata is cached in ``data/bulk_channel_cache.json`` after
    every channel.  Re-running resumes instantly; ``--refresh-cache`` refetches.
  * ``data/vault.jsonl`` is loaded verbatim, never written, and every video it
    references is excluded from ``data/train_bulk.jsonl``.
  * Thumbnails already present in ``data/thumbs/<vid>.jpg`` are reused; new ones
    prefer ``maxresdefault`` (max width 640) and fall back to letterbox-cropped
    ``hqdefault``.
  * A lean ``yt_data_bulk.zip`` is written with only the two JSONLs and the exact
    thumbnails they reference (disable with ``--no-zip``).

Run from the repository root:

    python scrape_bulk.py                      # full 5,000-pair build
    python scrape_bulk.py --max-channels 3     # quick smoke test
    python scrape_bulk.py --refresh-cache      # refetch all channel metadata
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import random
import ssl
import statistics
import sys
import zipfile
from datetime import datetime, timezone
from typing import Any

import aiohttp
import certifi
import yt_dlp
from PIL import Image, ImageStat

# --- Configuration ---------------------------------------------------------


def channel_handle(url: str) -> str:
    """Return a short channel handle such as ``Fireship`` from a channel URL."""
    return url.split("@", 1)[1].split("/", 1)[0]


def dedupe_channels(urls: list[str]) -> list[str]:
    """Drop duplicate channel URLs, comparing lowercase handles."""
    seen: set[str] = set()
    unique: list[str] = []
    for url in urls:
        key = channel_handle(url).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(url)
    return unique


CHANNELS: list[str] = [
    # --- The original 32 channels from scrape.py ---------------------------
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
    # --- Tech --------------------------------------------------------------
    "https://www.youtube.com/@LinusTechTips/videos",
    "https://www.youtube.com/@Dave2D/videos",
    "https://www.youtube.com/@UnboxTherapy/videos",
    "https://www.youtube.com/@JerryRigEverything/videos",
    "https://www.youtube.com/@AustinEvans/videos",
    "https://www.youtube.com/@TechLinked/videos",
    "https://www.youtube.com/@GamersNexus/videos",
    "https://www.youtube.com/@MrMobile/videos",
    # --- Video essays and media analysis -----------------------------------
    "https://www.youtube.com/@Vsauce/videos",
    "https://www.youtube.com/@TomScott/videos",
    "https://www.youtube.com/@Nerdwriter1/videos",
    "https://www.youtube.com/@Wisecrack/videos",
    "https://www.youtube.com/@SarahZ/videos",
    "https://www.youtube.com/@LindsayEllis/videos",
    "https://www.youtube.com/@Hbomberguy/videos",
    "https://www.youtube.com/@ContraPoints/videos",
    "https://www.youtube.com/@ThomasFlight/videos",
    # --- Documentaries -----------------------------------------------------
    "https://www.youtube.com/@DWDocumentary/videos",
    "https://www.youtube.com/@Vox/videos",
    "https://www.youtube.com/@RealEngineering/videos",
    "https://www.youtube.com/@PracticalEngineering/videos",
    "https://www.youtube.com/@Mustard/videos",
    "https://www.youtube.com/@SimonClark/videos",
    # --- Science -----------------------------------------------------------
    "https://www.youtube.com/@MinutePhysics/videos",
    "https://www.youtube.com/@SmarterEveryDay/videos",
    "https://www.youtube.com/@SteveMould/videos",
    "https://www.youtube.com/@SciShow/videos",
    "https://www.youtube.com/@AntonPetrov/videos",
    "https://www.youtube.com/@KyleHill/videos",
    # --- Finance and business ----------------------------------------------
    "https://www.youtube.com/@GrahamStephan/videos",
    "https://www.youtube.com/@AndreiJikh/videos",
    "https://www.youtube.com/@ThePlainBagel/videos",
    "https://www.youtube.com/@CompanyMan/videos",
    "https://www.youtube.com/@ModernMBA/videos",
    "https://www.youtube.com/@BusinessCasual/videos",
    "https://www.youtube.com/@HowMoneyWorks/videos",
    "https://www.youtube.com/@EconomicsExplained/videos",
    # --- Gaming and development --------------------------------------------
    "https://www.youtube.com/@ThePrimeagen/videos",
    "https://www.youtube.com/@GDC/videos",
    "https://www.youtube.com/@GameMakersToolkit/videos",
    "https://www.youtube.com/@Brackeys/videos",
    "https://www.youtube.com/@CodeBullet/videos",
    "https://www.youtube.com/@NoClip/videos",
    "https://www.youtube.com/@videogamedunkey/videos",
    "https://www.youtube.com/@InternetHistorian/videos",
    # --- History -----------------------------------------------------------
    "https://www.youtube.com/@HistoryTime/videos",
    "https://www.youtube.com/@KingsAndGenerals/videos",
    "https://www.youtube.com/@ExtraCredits/videos",
    "https://www.youtube.com/@OverSimplified/videos",
    "https://www.youtube.com/@TheHistocrat/videos",
    "https://www.youtube.com/@FallOfCivilizations/videos",
    # --- Comedy and commentary ---------------------------------------------
    "https://www.youtube.com/@KurtisConner/videos",
    "https://www.youtube.com/@CodyKo/videos",
    "https://www.youtube.com/@NoelMiller/videos",
    "https://www.youtube.com/@OrdinaryThings/videos",
    "https://www.youtube.com/@ScottTheWoz/videos",
    "https://www.youtube.com/@BigJoel/videos",
    # --- Creator economy ---------------------------------------------------
    "https://www.youtube.com/@ColinAndSamir/videos",
    "https://www.youtube.com/@ThinkMedia/videos",
    "https://www.youtube.com/@PeterMcKinnon/videos",
    "https://www.youtube.com/@AliAbdaal/videos",
    # --- Storytelling ------------------------------------------------------
    "https://www.youtube.com/@MrBallen/videos",
    "https://www.youtube.com/@BaileySarian/videos",
    "https://www.youtube.com/@EleanorNeale/videos",
    "https://www.youtube.com/@Wendigoon/videos",
]

BULK_CHANNELS: list[str] = dedupe_channels(CHANNELS)

YDL_OPTS: dict[str, Any] = {
    "extract_flat": "in_playlist",
    "playlistend": 400,
    "quiet": True,
    "ignoreerrors": True,
}

SKIP_NEWEST = 6             # newest uploads are still accumulating views
MIN_DURATION = 65           # seconds; ignore anything shorter when duration is known
BANGER_FACTOR = 2.2         # views >= 2.2 * local rolling median
FLOP_FACTOR = 0.45          # views <= 0.45 * local rolling median
LOCAL_WINDOW_RADIUS = 25    # median over positions [i-25, i+25]
MIN_CHANNEL_ENTRIES = 20    # below this use the whole-channel median instead
MIN_PAIR_RATIO = 3.0        # max(views) / min(views) must be at least this
MAX_POS_GAP = 40            # maximum recency-rank distance inside a pair
MAX_PAIRS_PER_CHANNEL = 100
DEFAULT_TARGET_PAIRS = 5000

DATA_DIR = os.path.join("data")
THUMB_DIR = os.path.join(DATA_DIR, "thumbs")
VAULT_PATH = os.path.join(DATA_DIR, "vault.jsonl")
TRAIN_BULK_PATH = os.path.join(DATA_DIR, "train_bulk.jsonl")
CACHE_PATH = os.path.join(DATA_DIR, "bulk_channel_cache.json")
ZIP_PATH = "yt_data_bulk.zip"

THUMB_URL = "https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
MAXRES_URL = "https://i.ytimg.com/vi/{vid}/maxresdefault.jpg"

MAX_THUMB_WIDTH = 640
DARK_BAND_THRESHOLD = 18    # mean grayscale brightness below this counts as a bar
LETTERBOX_BAND_FRACTION = 0.12

DOWNLOAD_CONCURRENCY = 16
HTTP_TIMEOUT = aiohttp.ClientTimeout(total=30)
USER_AGENT = "Mozilla/5.0 (compatible; yt-ab-model/1.0)"


# --- CLI -------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line switches."""
    parser = argparse.ArgumentParser(
        description=(
            "Build an age-matched bulk YouTube A/B packaging dataset, preserving "
            "the frozen vault and writing a lean yt_data_bulk.zip."
        )
    )
    parser.add_argument(
        "--target-pairs",
        type=int,
        default=DEFAULT_TARGET_PAIRS,
        help=f"maximum number of train pairs to keep (default {DEFAULT_TARGET_PAIRS})",
    )
    parser.add_argument(
        "--max-pos-gap",
        type=int,
        default=MAX_POS_GAP,
        help=f"maximum recency-rank distance inside a pair (default {MAX_POS_GAP})",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="refetch channel metadata instead of reusing data/bulk_channel_cache.json",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="do not write the lean yt_data_bulk.zip archive",
    )
    parser.add_argument(
        "--max-channels",
        type=int,
        default=0,
        help="only process the first N channels (0 means all; handy for smoke tests)",
    )
    return parser.parse_args(argv)


# --- yt-dlp / metadata helpers ---------------------------------------------


def fetch_entries(url: str) -> list[dict[str, Any]]:
    """Fetch the flat playlist entries for a channel /videos tab."""
    with yt_dlp.YoutubeDL(YDL_OPTS) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        return []
    return [entry for entry in (info.get("entries") or []) if entry]


def parse_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalise yt-dlp entries while preserving their newest-first ``pos``.

    Entries that cannot be labelled (missing id/title/views) are dropped, so the
    stored ``pos`` is the recency rank among the remaining, view-counted videos.
    """
    parsed: list[dict[str, Any]] = []
    for entry in entries:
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
        try:
            duration = int(duration) if duration is not None else None
        except (TypeError, ValueError):
            duration = None

        parsed.append(
            {
                "id": str(video_id),
                "title": str(title),
                "views": views,
                "duration": duration,
                "pos": len(parsed),
            }
        )
    return parsed


# --- Age-matched labelling / pairing ---------------------------------------


def rolling_medians(entries: list[dict[str, Any]]) -> list[float]:
    """Local rolling view median for every entry position.

    Window is ``[max(0, i-25) : min(n, i+26)]``.  Channels with fewer than 20
    entries fall back to the whole-channel median for every position.
    """
    n = len(entries)
    if n == 0:
        return []
    if n < MIN_CHANNEL_ENTRIES:
        median = float(statistics.median(entry["views"] for entry in entries))
        return [median] * n

    medians: list[float] = []
    for i in range(n):
        low = max(0, i - LOCAL_WINDOW_RADIUS)
        high = min(n, i + LOCAL_WINDOW_RADIUS + 1)
        medians.append(float(statistics.median(entry["views"] for entry in entries[low:high])))
    return medians


def build_channel_pairs(
    handle: str,
    entries: list[dict[str, Any]],
    max_pos_gap: int = MAX_POS_GAP,
) -> list[dict[str, Any]]:
    """Label entries against their local median and greedily form age-matched pairs.

    Candidates must be disjoint, within ``max_pos_gap`` recency ranks, and have a
    view ratio of at least ``MIN_PAIR_RATIO``.  All valid BANGER/FLOP combinations
    are sorted by nearest position (then strongest ratio) and greedily consumed.
    """
    if not entries:
        return []

    medians = rolling_medians(entries)
    bangers: list[dict[str, Any]] = []
    flops: list[dict[str, Any]] = []

    for entry in entries:
        if entry["pos"] < SKIP_NEWEST:
            continue  # newest uploads have unsettled view counts
        duration = entry.get("duration")
        if duration is not None and duration < MIN_DURATION:
            continue  # Shorts / very short clips

        median = medians[entry["pos"]]
        if median <= 0:
            continue

        if entry["views"] >= BANGER_FACTOR * median:
            bangers.append(entry)
        elif entry["views"] <= FLOP_FACTOR * median:
            flops.append(entry)

    candidates: list[tuple[int, float, dict[str, Any], dict[str, Any]]] = []
    for banger in bangers:
        for flop in flops:
            gap = abs(banger["pos"] - flop["pos"])
            if gap > max_pos_gap:
                continue
            high = max(banger["views"], flop["views"])
            low = max(1, min(banger["views"], flop["views"]))
            ratio = high / low
            if ratio < MIN_PAIR_RATIO:
                continue
            candidates.append((gap, -ratio, banger, flop))

    # Nearest recency ranks first; strong ratios break ties.
    candidates.sort(key=lambda item: (item[0], item[1]))

    used: set[str] = set()
    pairs: list[dict[str, Any]] = []
    for gap, neg_ratio, banger, flop in candidates:
        if len(pairs) >= MAX_PAIRS_PER_CHANNEL:
            break
        if banger["id"] in used or flop["id"] in used:
            continue
        used.add(banger["id"])
        used.add(flop["id"])
        pairs.append(
            {
                "channel": handle,
                "banger": banger,
                "flop": flop,
                "pos_gap": gap,
                "ratio": -neg_ratio,
            }
        )
    return pairs


def pair_video_ids(pair: dict[str, Any]) -> set[str]:
    """Return the two video IDs referenced by a raw pair."""
    return {pair["banger"]["id"], pair["flop"]["id"]}


def filter_vault_pairs(
    pairs: list[dict[str, Any]], vault_ids: set[str]
) -> list[dict[str, Any]]:
    """Drop any pair that touches a video ID present in the frozen vault."""
    return [pair for pair in pairs if not (pair_video_ids(pair) & vault_ids)]


# --- Thumbnail handling ----------------------------------------------------


def crop_letterbox(image: Image.Image) -> Image.Image:
    """Remove 4:3 black letterbox bars from an ``hqdefault`` thumbnail."""
    width, height = image.size
    target_h = round(width * 9 / 16)

    if height <= target_h + 2:
        return image

    band = max(1, round(height * LETTERBOX_BAND_FRACTION))
    gray = image.convert("L")
    top_mean = ImageStat.Stat(gray.crop((0, 0, width, band))).mean[0]
    bottom_mean = ImageStat.Stat(gray.crop((0, height - band, width, height))).mean[0]

    if top_mean >= DARK_BAND_THRESHOLD or bottom_mean >= DARK_BAND_THRESHOLD:
        return image

    top = (height - target_h) // 2
    return image.crop((0, top, width, top + target_h))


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
    """Download one clean 16:9 thumbnail, reusing an existing file when present."""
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
    headers = {"User-Agent": USER_AGENT}
    # The venv's Python has no usable system CA bundle, so use certifi's roots.
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_context)

    async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
        results = await asyncio.gather(
            *(download_thumbnail(session, semaphore, vid) for vid in video_ids)
        )

    return {vid for vid, ok in zip(video_ids, results) if ok}


# --- Records / files -------------------------------------------------------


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
        "pair_id": None,  # filled in after the final shuffle
        "channel": pair["channel"],
        "title_a": side_a["title"],
        "thumb_a": f"data/thumbs/{side_a['id']}.jpg",
        "title_b": side_b["title"],
        "thumb_b": f"data/thumbs/{side_b['id']}.jpg",
        "winner": winner,
        "views_a": views_a,
        "views_b": views_b,
        "ratio": ratio,
        "pos_gap": pair["pos_gap"],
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
    """Write records as UTF-8 JSONL, creating the parent directory if needed."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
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


def load_cache(path: str) -> dict[str, dict[str, Any]]:
    """Load the per-channel metadata cache; corrupt/missing cache yields {}."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"! Could not read cache {path}: {exc}", file=sys.stderr)
        return {}
    channels = payload.get("channels") if isinstance(payload, dict) else None
    return channels if isinstance(channels, dict) else {}


def save_cache(path: str, cache: dict[str, dict[str, Any]]) -> None:
    """Atomically persist the channel cache (called after every channel)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump({"channels": cache}, handle, ensure_ascii=False)
    os.replace(temp_path, path)


def write_lean_zip(
    zip_path: str,
    train_path: str,
    vault_path: str,
    thumb_dir: str,
    records: list[dict[str, Any]],
    vault_records: list[dict[str, Any]],
) -> int:
    """Write a lean archive: two JSONLs + only the thumbnails they reference."""
    referenced: set[str] = set()
    for record in records:
        referenced |= record_video_ids(record)
    for record in vault_records:
        referenced |= record_video_ids(record)

    missing = 0
    included = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(train_path, arcname="data/train_bulk.jsonl")
        if os.path.exists(vault_path):
            archive.write(vault_path, arcname="data/vault.jsonl")

        for video_id in sorted(referenced):
            path = os.path.join(thumb_dir, f"{video_id}.jpg")
            if not os.path.exists(path):
                missing += 1
                continue
            archive.write(path, arcname=f"data/thumbs/{video_id}.jpg")
            included += 1

    if missing:
        print(
            f"! {missing} referenced thumbnails were missing from the archive.",
            file=sys.stderr,
        )
    print(f"Archive thumbnails: {included} referenced JPEGs.")
    return os.path.getsize(zip_path)


# --- Entry point -----------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    """Execute one bulk scrape/resume pass."""
    random.seed(42)
    os.makedirs(THUMB_DIR, exist_ok=True)

    # The frozen vault is only ever read; it is never written by this script.
    vault_records = load_jsonl(VAULT_PATH)
    vault_ids: set[str] = set()
    for record in vault_records:
        vault_ids |= record_video_ids(record)
    print(
        f"Frozen vault: {len(vault_records)} records, "
        f"{len(vault_ids)} video IDs excluded from train_bulk.",
        file=sys.stderr,
    )

    cache = load_cache(CACHE_PATH)
    channels = BULK_CHANNELS[: args.max_channels] if args.max_channels > 0 else BULK_CHANNELS
    print(
        f"Channels: {len(channels)} unique handles "
        f"(playlistend={YDL_OPTS['playlistend']}, max_pos_gap={args.max_pos_gap}).",
        file=sys.stderr,
    )

    raw_pairs: list[dict[str, Any]] = []
    for index, url in enumerate(channels, start=1):
        handle = channel_handle(url)
        cached = cache.get(handle)
        entries: list[dict[str, Any]] | None = None

        if cached and not args.refresh_cache:
            entries = cached.get("entries") or []
            print(
                f"[{index}/{len(channels)}] [{handle}] cache hit: "
                f"{len(entries)} view-counted videos",
                file=sys.stderr,
            )
        else:
            print(f"[{index}/{len(channels)}] [{handle}] fetching {url}", file=sys.stderr)
            try:
                fetched = fetch_entries(url)
            except Exception as exc:  # noqa: BLE001 - keep going across channels
                print(f"[{handle}] fetch failed: {exc}", file=sys.stderr)
                fetched = []

            if fetched:
                entries = parse_entries(fetched)
                cache[handle] = {
                    "url": url,
                    "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "entries": entries,
                }
                save_cache(CACHE_PATH, cache)
            elif cached:
                entries = cached.get("entries") or []
                print(f"[{handle}] reusing previous cache after empty fetch.", file=sys.stderr)
            else:
                print(f"[{handle}] no entries and no cache; skipping.", file=sys.stderr)
                continue

        assert entries is not None
        pairs = build_channel_pairs(handle, entries, args.max_pos_gap)
        raw_pairs.extend(pairs)
        print(f"[{handle}] {len(entries)} videos -> {len(pairs)} age-matched pairs", file=sys.stderr)

    if not raw_pairs:
        print("No pairs could be built; leaving data files untouched.", file=sys.stderr)
        return

    fresh_pairs = filter_vault_pairs(raw_pairs, vault_ids)
    print(
        f"Pairs before vault filter: {len(raw_pairs)} | after: {len(fresh_pairs)}.",
        file=sys.stderr,
    )
    if not fresh_pairs:
        print("Every pair touched the frozen vault; leaving data files untouched.", file=sys.stderr)
        return

    random.shuffle(fresh_pairs)
    target = max(0, args.target_pairs)
    if target == 0:
        print("--target-pairs is 0; nothing to write.", file=sys.stderr)
        return

    # Small buffer so a few failed thumbnail downloads still fill the target.
    take = min(len(fresh_pairs), target + max(5, target // 20))
    candidates = fresh_pairs[:take]

    video_ids = sorted(
        {pair["banger"]["id"] for pair in candidates}
        | {pair["flop"]["id"] for pair in candidates}
    )
    print(f"Downloading/checking {len(video_ids)} thumbnails ...", file=sys.stderr)
    downloaded = asyncio.run(download_all(video_ids))
    print(f"{len(downloaded)}/{len(video_ids)} thumbnails ready.", file=sys.stderr)

    records: list[dict[str, Any]] = []
    for pair in candidates:
        if len(records) >= target:
            break
        if pair["banger"]["id"] not in downloaded or pair["flop"]["id"] not in downloaded:
            continue
        records.append(make_record(pair))

    if not records:
        print("No records survived thumbnail downloads; leaving data files untouched.", file=sys.stderr)
        return

    for index, record in enumerate(records):
        record["pair_id"] = f"bulk_{index:05d}"

    write_jsonl(TRAIN_BULK_PATH, records)
    print(
        f"\nWrote {len(records)} pairs to {TRAIN_BULK_PATH} "
        f"({len(set(record['channel'] for record in records))} channels)."
    )

    if args.no_zip:
        print("Skipping archive (--no-zip).")
        return

    size_bytes = write_lean_zip(
        ZIP_PATH, TRAIN_BULK_PATH, VAULT_PATH, THUMB_DIR, records, vault_records
    )
    print(f"Wrote lean archive {ZIP_PATH}: {size_bytes / (1024 * 1024):.1f} MB")


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
