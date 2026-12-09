#!/usr/bin/env python3
"""Build a browsable review of the blind A/B benchmark.

Reads:
    ./data/eval_results.json      (frontier models)
    ./data/vault.jsonl
    ./results/*_preds.json        (local trained/raw models, unless --frontier-only)

Writes:
    ./data/eval_review.html

Usage:
    .venv/bin/python build_eval_review.py
    .venv/bin/python build_eval_review.py --results-dir results
    .venv/bin/python build_eval_review.py --frontier-only

The page has a sticky filter bar (All Pairs / All Models Wrong / Most
Confident Misses / Disagreements), a leaderboard, a per-channel accuracy
matrix, and one card per vault pair with both thumbnails, real view counts,
the winner badge, and every model's pick, confidence, and reasoning.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import os
import re
import sys
from collections import defaultdict

RESULTS_PATH = os.path.join("data", "eval_results.json")
VAULT_PATH = os.path.join("data", "vault.jsonl")
OUTPUT_PATH = os.path.join("data", "eval_review.html")


# --- Helpers ---------------------------------------------------------------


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


def load_json(path: str):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}")
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def load_local_models(results_dir: str) -> list[dict]:
    """Load every local `*_preds.json` file from results_dir."""
    if not os.path.isdir(results_dir):
        print(
            f"Note: results directory {results_dir!r} not found; "
            "building a frontier-only review.",
            file=sys.stderr,
        )
        return []

    models = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*_preds.json"))):
        payload = load_json(path)
        label = payload.get("label") or os.path.basename(path)[: -len("_preds.json")]
        metrics = payload.get("metrics") or {}
        predictions = []
        for raw in payload.get("predictions") or []:
            item = dict(raw)
            item.setdefault("endpoint", payload.get("model", ""))
            predictions.append(item)
        models.append(
            {
                "alias": label,
                "model_id": payload.get("model", ""),
                "metrics": metrics,
                "errors": metrics.get("invalid", 0) or 0,
                "predictions": predictions,
            }
        )
    return models


def extract_thought(record: dict) -> str:
    """Return the model's reasoning, parsing `raw_text` when needed.

    Swap runs omit the top-level `thought` field and only store the raw
    model output, so fall back to the JSON payload's `thought` value.
    """
    thought = record.get("thought")
    if thought:
        return str(thought)

    raw_text = record.get("raw_text")
    if raw_text:
        try:
            parsed = json.loads(raw_text)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            parsed_thought = parsed.get("thought")
            if parsed_thought:
                return str(parsed_thought)

        # Malformed payload (e.g. unescaped quotes inside the thought):
        # pull the thought field out with a tolerant regex instead of
        # dumping raw JSON into the reasoning note.
        match = re.search(
            r'"thought"\s*:\s*"(.*?)"\s*,\s*"pick"', raw_text, re.S
        )
        if match:
            return (
                match.group(1)
                .replace('\\"', '"')
                .replace("\\n", "\n")
                .replace("\\t", "\t")
            )
        return str(raw_text)
    return ""


def format_swap_note(record: dict) -> str:
    """Compact rendering of probability diagnostics for swap runs."""
    parts = []
    for key in ("p_a_forward", "p_a_swapped"):
        value = record.get(key)
        if isinstance(value, (int, float)):
            parts.append(f"{key}={value:.6g}")
    return " · ".join(parts)


def badge_html(is_free: bool, is_local: bool) -> str:
    if is_free:
        return ' <span class="free-badge">FREE</span>'
    if is_local:
        return ' <span class="local-badge">LOCAL</span>'
    return ""


# --- Data assembly ---------------------------------------------------------


def assemble(
    results: dict,
    vault: list[dict],
    local_models: list[dict] | None = None,
) -> dict:
    local_models = local_models or []
    models = results.get("models") or []
    frontier_aliases = [model["alias"] for model in models]
    free_aliases = {model["alias"] for model in models if model.get("free")}
    local_aliases = {model["alias"] for model in local_models}
    model_aliases = frontier_aliases + [model["alias"] for model in local_models]

    # Index every raw prediction by (pair_id, alias), frontier + local.
    predictions: dict[str, dict[str, dict]] = defaultdict(dict)
    records_by_alias: dict[str, list[dict]] = defaultdict(list)
    for prediction in results.get("predictions") or []:
        predictions[prediction["pair_id"]][prediction["alias"]] = prediction
        records_by_alias[prediction["alias"]].append(prediction)
    for model in local_models:
        alias = model["alias"]
        records_by_alias[alias] = model["predictions"]
        for prediction in model["predictions"]:
            predictions[prediction["pair_id"]][alias] = prediction

    errors = {
        (error.get("pair_id"), error.get("alias")): error.get("error", "")
        for error in results.get("errors") or []
    }

    pairs = []
    for entry in vault:
        pair_id = entry["pair_id"]
        winner = entry["winner"]
        pair_predictions: dict[str, dict] = {}

        for alias in model_aliases:
            prediction = predictions[pair_id].get(alias)
            if prediction is None:
                pair_predictions[alias] = {
                    "missing": True,
                    "error": errors.get((pair_id, alias), "no prediction"),
                }
                continue

            pick = prediction.get("pick")
            invalid = bool(prediction.get("invalid")) or pick not in ("A", "B")
            confidence = prediction.get("confidence")
            if confidence is None:
                confidence = 0.5
            correct = (not invalid) and pick == winner
            brier_error = prediction.get("brier")
            if brier_error is None:
                brier_error = (confidence - (1.0 if correct else 0.0)) ** 2
            pair_predictions[alias] = {
                "missing": False,
                "pick": pick,
                "confidence": confidence,
                "thought": extract_thought(prediction),
                "swap_note": format_swap_note(prediction),
                "endpoint": prediction.get("endpoint", ""),
                "correct": correct,
                "invalid": invalid,
                "brier_error": brier_error,
            }

        answered = [p for p in pair_predictions.values() if not p["missing"]]
        wrong = [p for p in answered if not p["correct"]]
        picks = {p["pick"] for p in answered if p.get("pick") in ("A", "B")}
        miss_errors = [p["brier_error"] for p in wrong]

        pairs.append(
            {
                "pair_id": pair_id,
                "channel": entry["channel"],
                "title_a": entry["title_a"],
                "thumb_a": entry["thumb_a"],
                "views_a": entry["views_a"],
                "title_b": entry["title_b"],
                "thumb_b": entry["thumb_b"],
                "views_b": entry["views_b"],
                "winner": winner,
                "ratio": entry["ratio"],
                "preds": pair_predictions,
                "n_preds": len(answered),
                "all_wrong": len(answered) == len(model_aliases)
                and len(wrong) == len(answered)
                and bool(answered),
                "has_miss": bool(wrong),
                "max_miss_error": max(miss_errors) if miss_errors else 0.0,
                "disagreement": len(picks),
            }
        )

    pairs.sort(key=lambda item: item["pair_id"])

    # Leaderboard + pick balance, frontier and local side by side.
    model_specs = [
        {
            "alias": model["alias"],
            "free": bool(model.get("free")),
            "local": False,
            "metrics": model.get("metrics") or {},
            "errors": model.get("errors", 0),
        }
        for model in models
    ]
    for model in local_models:
        model_specs.append(
            {
                "alias": model["alias"],
                "free": False,
                "local": True,
                "metrics": model.get("metrics") or {},
                "errors": model.get("errors", 0),
            }
        )

    leaderboard = []
    for spec in model_specs:
        alias = spec["alias"]
        rows = records_by_alias.get(alias, [])
        metrics = spec["metrics"]
        n = metrics.get("n")
        if n is None:
            n = len(rows)
        pick_a = sum(1 for row in rows if row.get("pick") == "A")
        leaderboard.append(
            {
                "alias": alias,
                "free": spec["free"],
                "local": spec["local"],
                "accuracy": metrics.get("accuracy"),
                "brier": metrics.get("brier"),
                "n": n,
                "pct_a": (pick_a / n) if n else None,
                "pct_b": ((n - pick_a) / n) if n else None,
                "errors": spec["errors"],
            }
        )
    leaderboard.sort(
        key=lambda row: (
            row["accuracy"] is None,
            -(row["accuracy"] or 0.0),
            row["brier"] if row["brier"] is not None else 9.0,
        )
    )

    # Per-channel accuracy matrix.
    by_channel: dict[str, list[dict]] = defaultdict(list)
    for pair in pairs:
        by_channel[pair["channel"]].append(pair)

    channel_rows = []
    for channel in sorted(by_channel, key=lambda name: (-len(by_channel[name]), name)):
        entries = by_channel[channel]
        cells = {}
        for alias in model_aliases:
            answered = [
                pair["preds"][alias]
                for pair in entries
                if not pair["preds"][alias]["missing"]
            ]
            correct = sum(1 for pred in answered if pred["correct"])
            cells[alias] = (
                (correct / len(answered), len(answered)) if answered else None
            )
        channel_rows.append(
            {"channel": channel, "pairs": len(entries), "cells": cells}
        )

    counts = {
        "all": len(pairs),
        "all_wrong": sum(1 for pair in pairs if pair["all_wrong"]),
        "confident": sum(1 for pair in pairs if pair["has_miss"]),
        "disagreements": sum(1 for pair in pairs if pair["disagreement"] > 1),
        "predictions": sum(pair["n_preds"] for pair in pairs),
        "errors": sum(1 for pair in pairs for p in pair["preds"].values() if p["missing"]),
    }

    return {
        "models": model_aliases,
        "free_aliases": free_aliases,
        "local_aliases": local_aliases,
        "pairs": pairs,
        "leaderboard": leaderboard,
        "channel_rows": channel_rows,
        "counts": counts,
    }


# --- HTML pieces -----------------------------------------------------------


def thumb_source(thumb: str, public_thumbs: bool = False) -> str:
    """Resolve a thumbnail path to a local relative URL or YouTube's CDN.

    Local builds keep the existing ``thumbs/<file>.jpg`` layout. Public
    builds point at YouTube's public CDN so the page is fully self-contained
    and can be served from GitHub Pages.
    """
    filename = os.path.basename(thumb)
    if public_thumbs:
        video_id = os.path.splitext(filename)[0]
        return f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    return "thumbs/" + filename


def render_side(
    label: str,
    title: str,
    thumb: str,
    views: int,
    winner: bool,
    public_thumbs: bool = False,
) -> str:
    classes = "side winner" if winner else "side"
    badge = '<span class="win-badge">WINNER</span>' if winner else ""
    source = thumb_source(thumb, public_thumbs)
    return f"""
        <div class="{classes}">
          {badge}
          <div class="opt-label">Option {label}</div>
          <img src="{esc(source)}" alt="Thumbnail {label}" loading="lazy">
          <h3>{esc(title)}</h3>
          <div class="views"><strong>{format_views(views)}</strong> views
            <span class="exact">({int(views):,})</span></div>
        </div>"""


def render_model(
    alias: str, prediction: dict, is_free: bool, is_local: bool
) -> str:
    alias_html = (
        f'<span class="alias">{esc(alias)}</span>'
        f"{badge_html(is_free, is_local)}"
    )

    if prediction.get("missing"):
        reason = esc(prediction.get("error", "")[:240])
        return f"""
          <div class="model missing">
            <div class="model-head">{alias_html}<span class="verdict">no prediction</span></div>
            <div class="thought">{reason}</div>
          </div>"""

    invalid = prediction.get("invalid") or prediction.get("pick") not in ("A", "B")
    correct = prediction["correct"]
    if invalid:
        state = "invalid"
        pick_html = '<span class="pick pick-invalid">INVALID</span>'
        verdict = "invalid"
    else:
        state = "correct" if correct else "wrong"
        pick = esc(prediction["pick"])
        pick_html = f'<span class="pick pick-{pick}">{pick}</span>'
        verdict = "correct" if correct else "wrong"
    confidence = prediction["confidence"] * 100
    thought = esc(prediction["thought"])
    if prediction.get("swap_note"):
        thought += f'\n<span class="swap-note">{esc(prediction["swap_note"])}</span>'
    endpoint = esc(prediction.get("endpoint", ""))
    return f"""
          <div class="model {state}">
            <div class="model-head">
              {alias_html}
              {pick_html}
              <span class="conf">{confidence:.0f}%</span>
              <span class="verdict">{verdict}</span>
            </div>
            <div class="thought">{thought}</div>
            <div class="model-meta">Brier error {prediction['brier_error']:.4f} &middot; {endpoint}</div>
          </div>"""


def render_card(
    pair: dict,
    model_aliases: list[str],
    free_aliases: set[str],
    local_aliases: set[str],
    public_thumbs: bool = False,
) -> str:
    tags = []
    if pair["all_wrong"]:
        tags.append('<span class="tag tag-bad">all models wrong</span>')
    if pair["disagreement"] > 1:
        tags.append('<span class="tag">disagreement</span>')
    tag_html = "".join(tags)

    models_html = "".join(
        render_model(
            alias,
            pair["preds"][alias],
            alias in free_aliases,
            alias in local_aliases,
        )
        for alias in model_aliases
    )

    return f"""
    <article class="card"
      data-pair-id="{esc(pair['pair_id'])}"
      data-all-wrong="{int(pair['all_wrong'])}"
      data-has-miss="{int(pair['has_miss'])}"
      data-max-miss-error="{pair['max_miss_error']:.6f}"
      data-disagreement="{pair['disagreement']}">
      <div class="card-head">
        <span class="pid">{esc(pair['pair_id'])}</span>
        <span class="ch">{esc(pair['channel'])}</span>
        <span class="ratio">ratio {pair['ratio']:.1f}&times;</span>
        {tag_html}
      </div>
      <div class="matchup">
        {render_side("A", pair["title_a"], pair["thumb_a"], pair["views_a"], pair["winner"] == "A", public_thumbs)}
        {render_side("B", pair["title_b"], pair["thumb_b"], pair["views_b"], pair["winner"] == "B", public_thumbs)}
      </div>
      <div class="models">{models_html}</div>
    </article>"""


def render_leaderboard(rows: list[dict]) -> str:
    body = []
    for rank, row in enumerate(rows, 1):
        accuracy = (
            f"{row['accuracy'] * 100:.1f}%"
            if row["accuracy"] is not None
            else "&ndash;"
        )
        brier = f"{row['brier']:.4f}" if row["brier"] is not None else "&ndash;"
        pct_a = f"{row['pct_a'] * 100:.1f}%" if row["pct_a"] is not None else "&ndash;"
        pct_b = f"{row['pct_b'] * 100:.1f}%" if row["pct_b"] is not None else "&ndash;"
        free = "yes" if row["free"] else "&ndash;"
        model_name = esc(row["alias"]) + badge_html(
            row["free"], row.get("local", False)
        )
        body.append(
            f"""
            <tr>
              <td>{rank}</td>
              <td>{model_name}</td>
              <td>{free}</td>
              <td>{accuracy}</td>
              <td>{brier}</td>
              <td>{pct_a}</td>
              <td>{pct_b}</td>
              <td>{row['n']}</td>
              <td>{row['errors']}</td>
            </tr>"""
        )
    return f"""
      <table>
        <thead>
          <tr>
            <th>#</th><th>Model</th><th>Free</th><th>Accuracy</th>
            <th>Brier</th><th>% A</th><th>% B</th><th>N</th><th>Err</th>
          </tr>
        </thead>
        <tbody>{''.join(body)}</tbody>
      </table>"""


def render_channel_table(
    rows: list[dict],
    model_aliases: list[str],
    free_aliases: set[str],
    local_aliases: set[str],
) -> str:
    header = "".join(
        f"<th>{esc(alias)}{badge_html(alias in free_aliases, alias in local_aliases)}</th>"
        for alias in model_aliases
    )
    body = []
    for row in rows:
        cells = []
        for alias in model_aliases:
            cell = row["cells"][alias]
            if cell is None:
                cells.append("<td>&ndash;</td>")
            else:
                accuracy, n = cell
                cells.append(
                    f"<td>{accuracy * 100:.1f}% <span class=\"muted\">({n})</span></td>"
                )
        body.append(
            f"""
            <tr>
              <td>{esc(row['channel'])}</td>
              <td>{row['pairs']}</td>
              {''.join(cells)}
            </tr>"""
        )
    return f"""
      <table>
        <thead>
          <tr><th>Channel</th><th>Pairs</th>{header}</tr>
        </thead>
        <tbody>{''.join(body)}</tbody>
      </table>"""


def render_summary(data: dict) -> str:
    counts = data["counts"]
    chips = [
        ("Pairs", counts["all"]),
        ("Models", len(data["models"])),
        ("Predictions", counts["predictions"]),
        ("Missing", counts["errors"]),
        ("All-wrong", counts["all_wrong"]),
        ("Disagreements", counts["disagreements"]),
    ]
    chip_html = "".join(
        f'<span class="stat"><b>{value}</b> {esc(label)}</span>'
        for label, value in chips
    )
    return f"""
    <section class="summary">
      <div class="stat-row">{chip_html}</div>
      <div class="tables">
        <div class="table-wrap">
          <h2>Leaderboard</h2>
          {render_leaderboard(data['leaderboard'])}
        </div>
        <div class="table-wrap">
          <h2>Per-channel accuracy <span class="muted">(n in parentheses)</span></h2>
          {render_channel_table(data['channel_rows'], data['models'], data['free_aliases'], data['local_aliases'])}
        </div>
      </div>
    </section>"""


def render_filters(data: dict) -> str:
    counts = data["counts"]
    return f"""
    <div class="filter-bar">
      <div class="filter-buttons">
        <button class="filter active" data-filter="all">All Pairs ({counts['all']})</button>
        <button class="filter" data-filter="all-wrong">All Models Wrong ({counts['all_wrong']})</button>
        <button class="filter" data-filter="confident">Most Confident Misses ({counts['confident']})</button>
        <button class="filter" data-filter="disagreements">Disagreements ({counts['disagreements']})</button>
      </div>
      <div class="filter-note" id="sort-note"></div>
    </div>"""


# --- Page shell ------------------------------------------------------------

CSS = """
:root {
  color-scheme: dark;
  --bg: #0b0f14;
  --panel: #151a22;
  --panel2: #11161d;
  --line: #273040;
  --text: #e6ebf2;
  --muted: #8b97a8;
  --green: #22c55e;
  --red: #ef4444;
  --amber: #f59e0b;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.page-head { max-width: 1320px; margin: 0 auto; padding: 28px 20px 6px; }
h1 { margin: 0 0 6px; font-size: 26px; }
.sub { color: var(--muted); font-size: 13px; }
.sub a { color: #93c5fd; text-decoration: none; border-bottom: 1px solid rgba(147, 197, 253, .35); }
.sub a:hover { color: #bfdbfe; border-bottom-color: #bfdbfe; }
.header-cta { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 14px; }
.header-cta a {
  display: inline-flex; align-items: center; gap: 6px;
  border-radius: 9px; padding: 8px 13px; font-size: 12.5px; font-weight: 700;
  text-decoration: none; border: 1px solid var(--line);
}
.header-cta a.demo {
  color: #04140c; border-color: transparent;
  background: linear-gradient(135deg, #10b981, #34d399 60%, #3b82f6 150%);
  box-shadow: 0 8px 24px rgba(16, 185, 129, .18);
}
.header-cta a.demo:hover { filter: brightness(1.08); }
.header-cta a.colab {
  color: #d7e6ff; border-color: rgba(96, 165, 250, .35);
  background: rgba(59, 130, 246, .10);
}
.header-cta a.colab:hover { background: rgba(59, 130, 246, .2); border-color: rgba(96, 165, 250, .6); }
.stat-row { display: flex; flex-wrap: wrap; gap: 10px; margin: 16px 0; }
.stat {
  background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  padding: 8px 12px; font-size: 13px; color: var(--muted);
}
.stat b { font-size: 16px; color: var(--text); margin-right: 4px; }
.summary { max-width: 1320px; margin: 0 auto; padding: 0 20px; }
.tables { display: grid; grid-template-columns: 1fr 1.15fr; gap: 18px; }
@media (max-width: 980px) { .tables { grid-template-columns: 1fr; } }
.table-wrap {
  background: var(--panel); border: 1px solid var(--line); border-radius: 14px;
  padding: 14px 16px; overflow: auto;
}
h2 { font-size: 15px; margin: 0 0 10px; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td {
  padding: 6px 8px; text-align: right; border-bottom: 1px solid var(--line);
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--panel); }
.muted { color: var(--muted); }
.filter-bar {
  position: sticky; top: 0; z-index: 20;
  background: rgba(11, 15, 20, 0.92); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line); margin-top: 18px; padding: 10px 20px;
}
.filter-buttons {
  max-width: 1320px; margin: 0 auto; display: flex; gap: 8px; flex-wrap: wrap;
}
.filter {
  background: var(--panel); color: var(--text); border: 1px solid var(--line);
  border-radius: 999px; padding: 7px 14px; font-size: 13px; cursor: pointer;
}
.filter:hover { border-color: #3b4658; }
.filter.active { background: #1d4ed8; border-color: #2563eb; color: #fff; }
.filter-note {
  max-width: 1320px; margin: 8px auto 0; color: var(--muted); font-size: 12px;
}
.grid {
  max-width: 1320px; margin: 0 auto; padding: 20px;
  display: grid; gap: 20px;
}
.card {
  background: var(--panel); border: 1px solid var(--line); border-radius: 16px;
  padding: 16px;
}
.card-head {
  display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
  font-size: 12.5px; color: var(--muted); margin-bottom: 12px;
}
.pid { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--text); }
.ch { color: var(--text); font-weight: 600; }
.ratio { margin-left: auto; }
.tag {
  font-size: 11px; padding: 2px 8px; border-radius: 999px;
  border: 1px solid var(--line); color: var(--muted);
}
.tag-bad { color: #fecaca; border-color: #7f1d1d; background: #2a1215; }
.matchup { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
@media (max-width: 760px) { .matchup { grid-template-columns: 1fr; } }
.side {
  position: relative; border: 1px solid var(--line); border-radius: 12px;
  padding: 12px; background: var(--panel2);
}
.side.winner { border-color: var(--green); box-shadow: 0 0 0 1px var(--green) inset; }
.win-badge {
  position: absolute; top: 10px; right: 10px; background: var(--green);
  color: #052e16; font-size: 11px; font-weight: 800; letter-spacing: .05em;
  padding: 3px 9px; border-radius: 999px;
}
.opt-label {
  font-size: 11px; letter-spacing: .09em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 8px;
}
.side img {
  width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 8px;
  display: block; background: #000;
}
.side h3 { font-size: 14.5px; line-height: 1.35; margin: 10px 0 8px; }
.views { font-size: 12.5px; color: var(--muted); }
.views strong { color: var(--text); }
.exact { opacity: .75; }
.models {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 10px; margin-top: 14px;
}
.model {
  border: 1px solid var(--line); border-radius: 10px; padding: 10px;
  background: #10151c; border-left: 3px solid var(--line);
}
.model.correct { border-left-color: var(--green); }
.model.wrong { border-left-color: var(--red); }
.model.missing { border-left-color: var(--amber); opacity: .85; }
.model-head {
  display: flex; align-items: center; gap: 7px; flex-wrap: wrap;
  margin-bottom: 6px; font-size: 12px;
}
.alias { font-weight: 700; color: var(--text); }
.free-badge {
  font-size: 10px; color: #86efac; border: 1px solid #166534;
  border-radius: 999px; padding: 1px 6px;
}
.local-badge {
  font-size: 10px; color: #93c5fd; border: 1px solid #1e40af;
  border-radius: 999px; padding: 1px 6px;
}
.pick { font-weight: 800; border-radius: 6px; padding: 1px 7px; font-size: 12px; }
.pick-A { background: #1e3a8a; color: #bfdbfe; }
.pick-B { background: #4c1d95; color: #ddd6fe; }
.pick-invalid { background: #3a2a10; color: #fcd34d; }
.conf { color: var(--muted); }
.verdict { margin-left: auto; font-size: 11px; font-weight: 700; }
.model.correct .verdict { color: var(--green); }
.model.wrong .verdict { color: var(--red); }
.model.missing .verdict { color: var(--amber); }
.model.invalid { border-left-color: var(--amber); }
.model.invalid .verdict { color: var(--amber); }
.thought {
  font-size: 12.5px; line-height: 1.45; color: #c7d0dc;
  white-space: pre-wrap; max-height: 10.5em; overflow-y: auto;
}
.swap-note { color: var(--muted); font-size: 11px; }
.model-meta { margin-top: 7px; font-size: 11px; color: var(--muted); }
.empty { max-width: 1320px; margin: 0 auto; padding: 24px 20px 60px; color: var(--muted); }
"""

JS = """
const grid = document.getElementById('grid');
const allCards = Array.from(grid.querySelectorAll('.card'));
const buttons = Array.from(document.querySelectorAll('.filter'));
const empty = document.getElementById('empty');
const note = document.getElementById('sort-note');

const NOTES = {
  'all': 'All vault pairs, ordered by pair ID.',
  'all-wrong': 'Every model answered and every model was wrong, sorted by the worst Brier error.',
  'confident': 'At least one wrong pick, sorted by the highest Brier error (most confident miss first).',
  'disagreements': 'Models split between A and B, most divided first, then by worst Brier error.'
};

function num(card, key) {
  return parseFloat(card.dataset[key] || '0');
}

function byPair(a, b) {
  return a.dataset.pairId.localeCompare(b.dataset.pairId);
}

function order(list, filter) {
  if (filter === 'all') {
    list.sort(byPair);
  } else if (filter === 'disagreements') {
    list.sort((a, b) =>
      num(b, 'disagreement') - num(a, 'disagreement') ||
      num(b, 'maxMissError') - num(a, 'maxMissError') ||
      byPair(a, b));
  } else {
    list.sort((a, b) =>
      num(b, 'maxMissError') - num(a, 'maxMissError') || byPair(a, b));
  }
  return list;
}

function apply(filter) {
  let list = allCards.slice();
  if (filter === 'all-wrong') {
    list = list.filter(card => card.dataset.allWrong === '1');
  } else if (filter === 'confident') {
    list = list.filter(card => card.dataset.hasMiss === '1');
  } else if (filter === 'disagreements') {
    list = list.filter(card => Number(card.dataset.disagreement) > 1);
  }
  list = order(list, filter);
  grid.replaceChildren(...list);
  empty.hidden = list.length !== 0;
  buttons.forEach(button => button.classList.toggle('active', button.dataset.filter === filter));
  note.textContent = NOTES[filter] + ' Showing ' + list.length + ' pair' + (list.length === 1 ? '.' : 's.');
}

buttons.forEach(button => {
  button.addEventListener('click', () => apply(button.dataset.filter));
});
apply('all');
"""


def build_page(data: dict, public_thumbs: bool = False) -> str:
    generated = __import__("time").strftime("%Y-%m-%d %H:%M UTC", __import__("time").gmtime())
    cards_html = "".join(
        render_card(
            pair,
            data["models"],
            data["free_aliases"],
            data["local_aliases"],
            public_thumbs,
        )
        for pair in data["pairs"]
    )
    summary_html = render_summary(data)
    filters_html = render_filters(data)

    header_cta = ""
    if public_thumbs:
        title = "YouTube A/B Packaging Benchmark — Local 7B vs Frontier VLMs"
        subtitle = (
            f'Generated {esc(generated)} &middot; '
            f'{len(data["pairs"])} vault pairs &middot; {len(data["models"])} models &middot; '
            '<a href="https://github.com/Dachacho/yt-ab-model">github.com/Dachacho/yt-ab-model</a>'
        )
        header_cta = (
            '<div class="header-cta">\n'
            '  <a class="demo" href="./demo.html">'
            "Try Live Browser Demo (SigLIP 203M &middot; 70%) &rarr;</a>\n"
            '  <a class="colab" '
            'href="https://colab.research.google.com/github/Dachacho/yt-ab-model/blob/main/notebooks/demo.ipynb">'
            "Full 82% Direct 7B (Colab) &rarr;</a>\n"
            "</div>\n"
        )
    else:
        title = "Blind A/B Benchmark Review"
        subtitle = (
            f'Generated {esc(generated)} &middot; '
            f'{len(data["pairs"])} vault pairs &middot; {len(data["models"])} models'
        )

    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{esc(title)}</title>\n"
        f"<style>{CSS}</style>\n"
        "</head>\n<body>\n"
        '<header class="page-head">\n'
        f"  <h1>{esc(title)}</h1>\n"
        f'  <div class="sub">{subtitle}</div>\n'
        f"{header_cta}"
        "</header>\n"
        f"{summary_html}\n"
        f"{filters_html}\n"
        f'<main id="grid" class="grid">{cards_html}\n</main>\n'
        '<div id="empty" class="empty" hidden>No pairs match this filter.</div>\n'
        f"<script>{JS}</script>\n"
        "</body>\n</html>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        default=RESULTS_PATH,
        help=f"frontier results JSON (default: {RESULTS_PATH})",
    )
    parser.add_argument(
        "--vault",
        default=VAULT_PATH,
        help=f"vault pairs JSONL (default: {VAULT_PATH})",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
        help=f"generated HTML path (default: {OUTPUT_PATH})",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="directory of local *_preds.json files (default: results)",
    )
    parser.add_argument(
        "--frontier-only",
        action="store_true",
        help="ignore local *_preds.json and render frontier models only",
    )
    parser.add_argument(
        "--public-thumbs",
        action="store_true",
        help=(
            "load thumbnails from YouTube's public CDN "
            "(https://i.ytimg.com/vi/<id>/hqdefault.jpg) for a "
            "self-contained GitHub Pages build"
        ),
    )
    args = parser.parse_args()

    results = load_json(args.results)
    vault = load_jsonl(args.vault)
    local_models = [] if args.frontier_only else load_local_models(args.results_dir)
    data = assemble(results, vault, local_models)
    page = build_page(data, public_thumbs=args.public_thumbs)

    output_dir = os.path.dirname(args.output) or "."
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(page)

    counts = data["counts"]
    print(f"Wrote {args.output}")
    print(
        f"  pairs={counts['all']} models={len(data['models'])} "
        f"(frontier={len(results.get('models') or [])}, "
        f"local={len(local_models)}) "
        f"predictions={counts['predictions']} "
        f"all_wrong={counts['all_wrong']} "
        f"confident_misses={counts['confident']} "
        f"disagreements={counts['disagreements']}"
    )


if __name__ == "__main__":
    main()
