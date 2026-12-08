#!/usr/bin/env python3
"""Audit the Phase 1 dataset and render a browsable sample.

Prints terminal statistics for train/vault and writes ``data/audit.html`` with
30 random side-by-side pairs. Open the HTML directly in a browser; thumbnails
resolve relative to ``data/``.

Run from the repository root:

    python audit.py
"""

from __future__ import annotations

import html
import json
import os
import random
from collections import Counter

DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.jsonl")
VAULT_PATH = os.path.join(DATA_DIR, "vault.jsonl")
AUDIT_PATH = os.path.join(DATA_DIR, "audit.html")
SAMPLE_SIZE = 30


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    records: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_views(count: int) -> str:
    count = int(count)
    if count >= 1_000_000_000:
        value, suffix = count / 1_000_000_000, "B"
    elif count >= 1_000_000:
        value, suffix = count / 1_000_000, "M"
    elif count >= 1_000:
        value, suffix = count / 1_000, "K"
    else:
        return f"{count:,}"
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{text}{suffix}"


def print_stats(train: list[dict], vault: list[dict]) -> None:
    total = len(train) + len(vault)
    print(f"Total pairs: {total}")
    print(f"  train.jsonl: {len(train)}")
    print(f"  vault.jsonl: {len(vault)}")

    if total == 0:
        return

    print("\nPairs per channel:")
    counts = Counter(record["channel"] for record in train + vault)
    for channel, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {channel:<24} {count}")

    winners_a = sum(1 for record in train + vault if record["winner"] == "A")
    winners_b = total - winners_a
    print(f"\nWinner distribution:")
    print(f"  A: {winners_a} ({winners_a / total * 100:.1f}%)")
    print(f"  B: {winners_b} ({winners_b / total * 100:.1f}%)")


def side_html(label: str, title: str, thumb: str, views: int, is_winner: bool) -> str:
    source = "thumbs/" + os.path.basename(thumb)
    classes = "side winner" if is_winner else "side"
    badge = '<span class="badge">WINNER</span>' if is_winner else ""
    return f"""
        <div class="{classes}">
          {badge}
          <div class="label">Option {label}</div>
          <img src="{html.escape(source, quote=True)}" alt="Thumbnail {label}" loading="lazy">
          <h3>{html.escape(title)}</h3>
          <div class="views">{html.escape(format_views(views))} views</div>
        </div>"""


def pair_html(record: dict) -> str:
    left = side_html(
        "A", record["title_a"], record["thumb_a"], record["views_a"],
        record["winner"] == "A",
    )
    right = side_html(
        "B", record["title_b"], record["thumb_b"], record["views_b"],
        record["winner"] == "B",
    )
    return f"""
      <section class="pair">
        <div class="pair-head">
          <span class="pid">{html.escape(str(record.get('pair_id', '')))}</span>
          <span class="ch">{html.escape(record['channel'])}</span>
          <span class="ratio">ratio {record['ratio']:.1f}x</span>
        </div>
        <div class="matchup">{left}{right}</div>
      </section>"""


def build_html(records: list[dict], total: int) -> str:
    winners_a = sum(1 for record in records if record["winner"] == "A")
    cards = "".join(pair_html(record) for record in records)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>YouTube A/B Packaging Audit</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0e1116;
      --card: #171b22;
      --line: #2a303a;
      --text: #e6e9ef;
      --muted: #8b94a3;
      --green: #22c55e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 32px 20px 64px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    header {{ max-width: 1200px; margin: 0 auto 28px; }}
    h1 {{ margin: 0 0 6px; font-size: 26px; }}
    .sub {{ color: var(--muted); font-size: 14px; }}
    .grid {{ max-width: 1200px; margin: 0 auto; display: grid; gap: 22px; }}
    .pair {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 16px;
    }}
    .pair-head {{
      display: flex; gap: 12px; align-items: center;
      margin-bottom: 12px; font-size: 13px; color: var(--muted);
    }}
    .pid {{ font-family: ui-monospace, monospace; color: var(--text); }}
    .ch {{ font-weight: 600; color: var(--text); }}
    .ratio {{ margin-left: auto; }}
    .matchup {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .side {{
      position: relative;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      background: #11151b;
    }}
    .side.winner {{ border-color: var(--green); box-shadow: 0 0 0 1px var(--green) inset; }}
    .label {{ font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }}
    .side img {{ width: 100%; aspect-ratio: 16/9; object-fit: cover; border-radius: 8px; display: block; background: #000; }}
    .side h3 {{ font-size: 15px; line-height: 1.35; margin: 12px 0 8px; }}
    .views {{ font-size: 13px; color: var(--muted); }}
    .badge {{
      position: absolute; top: 10px; right: 10px;
      background: var(--green); color: #052e16;
      font-size: 11px; font-weight: 800; letter-spacing: .06em;
      padding: 4px 8px; border-radius: 999px;
    }}
    @media (max-width: 720px) {{
      .matchup {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>YouTube A/B Packaging Audit</h1>
    <div class="sub">
      Showing {len(records)} of {total} pairs &middot; winner A {winners_a} / winner B {len(records) - winners_a} in this sample
    </div>
  </header>
  <main class="grid">{cards}
  </main>
</body>
</html>
"""


def main() -> None:
    train = load_jsonl(TRAIN_PATH)
    vault = load_jsonl(VAULT_PATH)
    print_stats(train, vault)

    records = train + vault
    if not records:
        print("\nNo pairs found; run scrape.py first. No HTML written.")
        return

    sample = random.sample(records, min(SAMPLE_SIZE, len(records)))
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(AUDIT_PATH, "w", encoding="utf-8") as handle:
        handle.write(build_html(sample, len(records)))
    print(f"\nWrote {AUDIT_PATH} with {len(sample)} random pairs.")


if __name__ == "__main__":
    main()
