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
        return '<span class="tag tag-free">[free]</span>'
    if is_local:
        return '<span class="tag tag-local">[local]</span>'
    return '<span class="tag tag-frontier">[frontier]</span>'


def excerpt_text(text: str, limit: int = 160) -> str:
    """One-line, escaped gist of a model's reasoning for the collapsed row."""
    flat = re.sub(r"\s+", " ", text or "").strip()
    if not flat:
        return "No reasoning captured."
    if len(flat) > limit:
        flat = flat[:limit].rsplit(" ", 1)[0].rstrip(",.;:") + "…"
    return esc(flat)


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
    classes = "side is-winner" if winner else "side"
    badge = '<span class="winner-flag">winner</span>' if winner else ""
    source = thumb_source(thumb, public_thumbs)
    return f"""
        <div class="{classes}">
          <figure class="thumb">
            {badge}
            <img src="{esc(source)}" alt="Thumbnail {label}" loading="lazy">
          </figure>
          <p class="side-title" title="{esc(title)}">{esc(title)}</p>
          <p class="side-views">{format_views(views)} views</p>
        </div>"""


def render_model(
    alias: str, prediction: dict, is_free: bool, is_local: bool
) -> str:
    if prediction.get("missing"):
        reason = esc(prediction.get("error", "")[:200])
        return f"""
        <div class="verdict is-missing">
          <div class="v-row">
            <span class="v-name">{esc(alias)}</span>
            <span class="v-pick">n/a</span>
            <span class="v-plus" aria-hidden="true"></span>
          </div>
          <p class="v-note">{reason}</p>
        </div>"""

    invalid = prediction.get("invalid") or prediction.get("pick") not in ("A", "B")
    confidence = prediction["confidence"] * 100
    thought = esc(prediction["thought"])
    if prediction.get("swap_note"):
        thought += f'\n<span class="swap-note">{esc(prediction["swap_note"])}</span>'

    if invalid:
        state = "is-invalid"
        pick_html = '<span class="v-pick">invalid</span>'
    else:
        state = "is-correct" if prediction["correct"] else "is-wrong"
        mark = "&#10003;" if prediction["correct"] else "&#10007;"
        pick_html = (
            f'<span class="v-pick">{mark} {esc(prediction["pick"])} '
            f'{confidence:.0f}%</span>'
        )

    return f"""
        <details class="verdict {state}">
          <summary class="v-row">
            <span class="v-name">{esc(alias)}</span>
            {pick_html}
            <span class="v-plus" aria-hidden="true"></span>
          </summary>
          <div class="v-thought">{thought}</div>
          <div class="v-meta">brier {prediction['brier_error']:.4f}</div>
        </details>"""


def format_ratio(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}".rstrip("0").rstrip(".")


def display_pair_id(value: str) -> str:
    """Drop the ``pair_`` storage prefix for the printed card label."""
    return re.sub(r"^pair[_-]?", "", str(value), flags=re.I)


def render_card(
    pair: dict,
    model_aliases: list[str],
    free_aliases: set[str],
    local_aliases: set[str],
    public_thumbs: bool = False,
) -> str:
    tags = []
    if pair["all_wrong"]:
        tags.append('<span class="tag tag-bad">all wrong</span>')
    if pair["disagreement"] > 1:
        tags.append('<span class="tag tag-split">split</span>')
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
      <header class="card-head">
        <span class="card-id">#{esc(display_pair_id(pair['pair_id']))}</span>
        <span class="card-sep">·</span>
        <span class="card-channel">{esc(pair['channel'])}</span>
        <span class="card-sep">·</span>
        <span class="card-ratio">{format_ratio(pair['ratio'])}&times;</span>
        <span class="card-tags">{tag_html}</span>
      </header>
      <div class="matchup">
        {render_side("A", pair["title_a"], pair["thumb_a"], pair["views_a"], pair["winner"] == "A", public_thumbs)}
        {render_side("B", pair["title_b"], pair["thumb_b"], pair["views_b"], pair["winner"] == "B", public_thumbs)}
      </div>
      <div class="verdicts">{models_html}</div>
    </article>"""


def render_leaderboard(rows: list[dict]) -> str:
    body = []
    for rank, row in enumerate(rows, 1):
        accuracy = row["accuracy"]
        if accuracy is None:
            accuracy_html = '<span class="dim">&mdash;</span>'
        else:
            width = max(0.0, min(100.0, accuracy * 100))
            fill_class = " is-local" if row.get("local") else ""
            accuracy_html = (
                '<span class="acc">'
                f'<span class="acc-track"><span class="acc-fill{fill_class}" '
                f'style="width:{width:.1f}%"></span></span>'
                f'<span class="acc-val">{accuracy * 100:.1f}%</span>'
                "</span>"
            )
        brier = f"{row['brier']:.4f}" if row["brier"] is not None else "&mdash;"
        pct_a = f"{row['pct_a'] * 100:.1f}%" if row["pct_a"] is not None else "&mdash;"
        pct_b = f"{row['pct_b'] * 100:.1f}%" if row["pct_b"] is not None else "&mdash;"
        row_class = ' class="is-local"' if row.get("local") else ""
        body.append(
            f"""
            <tr{row_class}>
              <td><span class="rank">{rank:02d}</span></td>
              <td><span class="model-name">{esc(row['alias'])}</span>{badge_html(row['free'], row.get('local', False))}</td>
              <td>{accuracy_html}</td>
              <td class="num">{brier}</td>
              <td class="num dim">{pct_a}</td>
              <td class="num dim">{pct_b}</td>
              <td class="num dim">{row['n']}</td>
              <td class="num dim">{row['errors']}</td>
            </tr>"""
        )
    return f"""
      <div class="table-panel">
        <div class="table-scroll">
          <table class="leaderboard">
            <thead>
              <tr>
                <th>#</th><th>model</th><th>accuracy</th><th>brier</th>
                <th>%a</th><th>%b</th><th>n</th><th>err</th>
              </tr>
            </thead>
            <tbody>{''.join(body)}</tbody>
          </table>
        </div>
      </div>"""


def render_channel_table(
    rows: list[dict],
    model_aliases: list[str],
    free_aliases: set[str],
    local_aliases: set[str],
) -> str:
    header = "".join(
        f'<th class="c-model">{esc(alias)}</th>'
        for alias in model_aliases
    )
    body = []
    for row in rows:
        cells = []
        for alias in model_aliases:
            cell = row["cells"][alias]
            if cell is None:
                cells.append('<td class="num"><span class="dim">&mdash;</span></td>')
            else:
                accuracy, n = cell
                if accuracy >= 0.67:
                    tone = "cell-hi"
                elif accuracy >= 0.5:
                    tone = "cell-mid"
                else:
                    tone = "cell-lo"
                cells.append(
                    f'<td class="num {tone}"><span class="cell-acc">{accuracy * 100:.0f}%</span>'
                    f'<span class="cell-n">{n}</span></td>'
                )
        body.append(
            f"""
            <tr>
              <td class="c-channel">{esc(row['channel'])}</td>
              <td class="num c-pairs">{row['pairs']}</td>
              {''.join(cells)}
            </tr>"""
        )
    return f"""
      <div class="table-panel">
        <div class="table-scroll">
          <table class="matrix">
            <thead>
              <tr><th class="c-channel">channel</th><th class="num">pairs</th>{header}</tr>
            </thead>
            <tbody>{''.join(body)}</tbody>
          </table>
        </div>
      </div>"""


def render_summary(data: dict) -> str:
    counts = data["counts"]
    return f"""
    <section class="block" aria-labelledby="leaderboard-title">
      <div class="sec-head">
        <h2 id="leaderboard-title">leaderboard</h2>
        <span class="sec-note">{len(data['models'])} models · accuracy, then brier</span>
      </div>
      {render_leaderboard(data['leaderboard'])}
      <p class="table-note">{counts['predictions']} predictions · {counts['errors']} missing</p>
    </section>
    <section class="block" aria-labelledby="matrix-title">
      <div class="sec-head">
        <h2 id="matrix-title">per-channel</h2>
        <span class="sec-note">{len(data['channel_rows'])} channels × {len(data['models'])} models</span>
      </div>
      {render_channel_table(data['channel_rows'], data['models'], data['free_aliases'], data['local_aliases'])}
    </section>"""


def render_filters(data: dict) -> str:
    counts = data["counts"]
    def tab(value: str, label: str, count: int, active: bool = False) -> str:
        pressed = "true" if active else "false"
        state = " active" if active else ""
        return (
            f'<button class="filter{state}" data-filter="{value}" '
            f'aria-pressed="{pressed}">{label} <span class="filter-count">{count}</span></button>'
        )

    return f"""
    <div class="filter-bar">
      <div class="filter-inner">
        <div class="filter-tabs" role="group" aria-label="Filter pairs">
          {tab('all', 'all', counts['all'], True)}
          <span class="fsep" aria-hidden="true">·</span>
          {tab('all-wrong', 'wrong', counts['all_wrong'])}
          <span class="fsep" aria-hidden="true">·</span>
          {tab('confident', 'misses', counts['confident'])}
          <span class="fsep" aria-hidden="true">·</span>
          {tab('disagreements', 'split', counts['disagreements'])}
        </div>
        <span class="filter-note" id="sort-note"></span>
      </div>
    </div>"""


# --- Page shell ------------------------------------------------------------

CSS = """
:root{
  color-scheme:dark;
  --canvas:#0A0A0A;
  --surface:#111111;
  --surface-2:#161616;
  --line:#222222;
  --line-2:#333333;
  --ink:#EDEDED;
  --ink-2:#A3A3A3;
  --muted:#666666;
  --green:#34D399;
  --red:#F87171;
  --amber:#FBBF24;
  --mono:'Berkeley Mono','IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
  --measure:1120px;
}
*,*::before,*::after{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{
  margin:0;background:var(--canvas);color:var(--ink);
  font-family:var(--mono);font-size:13px;line-height:1.5;
  font-variant-numeric:tabular-nums;
  -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;
}
::selection{background:var(--ink);color:var(--canvas)}
a{color:inherit;text-decoration:none}
button{font:inherit;color:inherit}
img{max-width:100%}
.num{font-variant-numeric:tabular-nums}
.dim{color:var(--muted)}

/* Header */
.top{border-bottom:1px solid var(--line)}
.top-inner{
  max-width:var(--measure);margin:0 auto;padding:15px 24px;
  display:flex;align-items:center;justify-content:space-between;gap:20px;
}
.brand{font-size:12px;font-weight:500;letter-spacing:.02em;color:var(--ink)}
.links{display:flex;align-items:center;gap:12px;font-size:11.5px;color:var(--muted);flex-wrap:wrap}
.links a{transition:color .12s ease}
.links a:hover{color:var(--ink)}
.links .fsep{color:var(--line-2)}

/* Hero */
main{display:block}
.page{max-width:var(--measure);margin:0 auto;padding:0 24px}
.hero{padding:52px 0 0}
.hero h1{margin:0;font-size:26px;font-weight:500;letter-spacing:-.01em;color:var(--ink)}
.hero-sub{margin:8px 0 0;font-size:12px;color:var(--ink-2)}
.stats{
  display:flex;flex-wrap:wrap;margin:22px 0 0;
  border-top:1px solid var(--line);border-bottom:1px solid var(--line);
}
.stat{
  padding:11px 22px;border-right:1px solid var(--line);
  font-size:11.5px;color:var(--ink-2);white-space:nowrap;
}
.stat:first-child{padding-left:0}
.stat:last-child{border-right:0}
.stat b{font-weight:600;color:var(--ink)}

/* Sections */
.block{margin-top:48px}
.sec-head{
  display:flex;align-items:baseline;justify-content:space-between;gap:16px;
  padding-top:12px;border-top:1px solid var(--line-2);margin-bottom:12px;
}
.sec-head h2{
  margin:0;font-size:12px;font-weight:500;letter-spacing:.06em;
  text-transform:lowercase;color:var(--ink);
}
.sec-note{font-size:10.5px;color:var(--muted);text-align:right}
.table-note{margin:9px 0 0;font-size:10.5px;color:var(--muted)}

/* Tables */
.table-panel{background:var(--surface);border:1px solid var(--line);border-radius:3px;overflow:hidden}
.table-scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:12px}
thead th{
  font-size:9.5px;font-weight:500;letter-spacing:.08em;text-transform:uppercase;
  color:var(--muted);text-align:right;padding:9px 12px;
  border-bottom:1px solid var(--line);white-space:nowrap;background:var(--surface);
}
thead th:first-child{text-align:left}
tbody td{
  padding:8px 12px;border-bottom:1px solid #1A1A1A;
  text-align:right;white-space:nowrap;vertical-align:middle;
}
tbody td:first-child{text-align:left}
tbody tr:last-child td{border-bottom:0}
tbody tr{transition:background .1s ease}
tbody tr:hover{background:var(--surface-2)}
.leaderboard{table-layout:fixed;min-width:780px}
.leaderboard th:first-child,.leaderboard td:first-child{width:46px;padding-left:14px}
.leaderboard th:nth-child(2),.leaderboard td:nth-child(2){text-align:left}
.leaderboard th:nth-child(3),.leaderboard td:nth-child(3){width:168px}
.leaderboard th:nth-child(4),.leaderboard td:nth-child(4){width:74px}
.leaderboard th:nth-child(5),.leaderboard td:nth-child(5),
.leaderboard th:nth-child(6),.leaderboard td:nth-child(6){width:62px}
.leaderboard th:nth-child(7),.leaderboard td:nth-child(7),
.leaderboard th:nth-child(8),.leaderboard td:nth-child(8){width:52px}
.rank{font-size:10.5px;color:var(--muted)}
.model-name{font-weight:500;font-size:12px;color:var(--ink)}
tbody tr.is-local td:first-child{box-shadow:inset 2px 0 0 var(--green)}
.tag{
  display:inline-block;margin-left:6px;font-size:9.5px;font-weight:400;
  color:var(--muted);vertical-align:1px;
}
.tag-local{color:var(--green);opacity:.85}
.tag-free{color:var(--ink-2)}
.tag-frontier{color:var(--muted)}
.tag-bad{color:var(--amber)}
.tag-split{color:var(--muted)}
.acc{display:inline-flex;align-items:center;gap:9px;justify-content:flex-end}
.acc-track{width:72px;height:2px;background:#262626;overflow:hidden;flex:0 0 auto}
.acc-fill{display:block;height:100%;background:var(--ink);opacity:.55}
.acc-fill.is-local{background:var(--green);opacity:.95}
.acc-val{font-size:11.5px;font-weight:500;min-width:46px;text-align:right;color:var(--ink)}

/* Channel matrix */
.matrix th.c-channel{
  position:sticky;left:0;z-index:2;text-align:left;
  background:var(--surface);min-width:142px;
}
.matrix th.c-model{
  font-size:9px;letter-spacing:.01em;padding:8px 5px;
  text-align:center;text-transform:none;
}
.matrix td{padding:6px 5px;text-align:center}
.matrix td.c-channel{
  text-align:left;font-weight:500;font-size:11.5px;position:sticky;left:0;
  background:var(--surface);border-right:1px solid var(--line);
  z-index:1;min-width:142px;
}
.matrix tbody tr:hover td.c-channel{background:var(--surface-2)}
.cell-hi{background:rgba(52,211,153,.09)}
.cell-mid{background:rgba(255,255,255,.035)}
.cell-lo{background:rgba(248,113,113,.09)}
.cell-acc{font-size:10.5px;color:var(--ink-2)}
.cell-hi .cell-acc{color:#6EE7B7}
.cell-lo .cell-acc{color:#FCA5A5}
.cell-n{font-size:8.5px;color:var(--muted);margin-left:3px}

/* Sticky filter bar */
.filter-bar{
  position:sticky;top:0;z-index:30;margin-top:44px;
  background:rgba(10,10,10,.9);
  -webkit-backdrop-filter:blur(12px);backdrop-filter:blur(12px);
  border-bottom:1px solid var(--line);
}
.filter-inner{
  max-width:var(--measure);margin:0 auto;padding:9px 24px;
  display:flex;align-items:center;gap:8px 20px;flex-wrap:wrap;
}
.filter-tabs{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.filter{
  appearance:none;border:0;background:transparent;padding:3px 0;cursor:pointer;
  font-size:11.5px;color:var(--muted);transition:color .12s ease;
}
.filter:hover{color:var(--ink-2)}
.filter.active{color:var(--ink)}
.filter-count{font-size:10px;color:var(--muted);margin-left:2px}
.filter.active .filter-count{color:var(--ink-2)}
.fsep{color:var(--line-2);font-size:11px}
.filter-note{margin-left:auto;font-size:10.5px;color:var(--muted)}

/* Gallery */
.gallery{padding:26px 0 0}
.grid{display:grid;gap:14px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:3px;padding:15px 16px 16px}
.card-head{
  display:flex;align-items:center;gap:7px;flex-wrap:wrap;
  padding-bottom:11px;margin-bottom:12px;border-bottom:1px solid var(--line);
  font-size:11px;color:var(--muted);
}
.card-id{color:var(--ink-2)}
.card-sep{color:var(--line-2)}
.card-channel{color:var(--ink-2)}
.card-ratio{color:var(--muted)}
.card-tags{margin-left:auto;display:flex;gap:8px}
.matchup{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.side{min-width:0}
.thumb{
  position:relative;margin:0;aspect-ratio:16/9;overflow:hidden;
  border:1px solid var(--line);border-radius:2px;background:#0D0D0D;
}
.side.is-winner .thumb{border-color:var(--green)}
.thumb img{width:100%;height:100%;object-fit:cover;display:block;opacity:.94}
.winner-flag{
  position:absolute;top:0;left:0;z-index:2;
  background:var(--green);color:#0A0A0A;font-size:9px;font-weight:600;
  letter-spacing:.04em;padding:2px 6px;border-radius:0 0 2px 0;
}
.side-title{
  margin:6px 0 0;font-size:11.5px;color:var(--ink-2);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.side-views{margin:2px 0 0;font-size:10px;color:var(--muted)}

/* Verdicts */
.verdicts{
  display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
  column-gap:22px;margin-top:14px;border-top:1px solid var(--line);padding-top:2px;
}
.verdict{border-top:1px solid #1A1A1A;padding:6px 0;min-width:0}
.verdict:nth-child(-n+3){border-top:0}
.verdict summary{list-style:none;cursor:pointer}
.verdict summary::-webkit-details-marker{display:none}
.verdict summary::marker{content:""}
.v-row{display:grid;grid-template-columns:minmax(0,1fr) auto 8px;align-items:center;gap:8px}
.v-name{
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
  font-size:10.5px;color:var(--ink-2);
}
.v-name .tag{margin-left:5px;font-size:9px}
.v-pick{font-size:10.5px;font-weight:500;white-space:nowrap;color:var(--muted)}
.is-correct .v-pick{color:var(--green)}
.is-wrong .v-pick{color:var(--red)}
.is-invalid .v-pick,.is-missing .v-pick{color:var(--amber)}
.v-plus{position:relative;width:8px;height:8px;justify-self:end}
.v-plus::before,.v-plus::after{content:"";position:absolute;background:var(--line-2)}
.v-plus::before{top:3.5px;left:0;width:8px;height:1px}
.v-plus::after{top:0;left:3.5px;width:1px;height:8px}
details[open] .v-plus::after{transform:scaleY(0)}
.v-thought{
  margin:6px 0 0;padding-left:8px;border-left:1px solid var(--line);
  font-size:10.5px;line-height:1.55;color:var(--ink-2);
  white-space:pre-wrap;overflow-wrap:break-word;
}
.v-meta{margin-top:3px;font-size:9.5px;color:var(--muted)}
.swap-note{display:block;margin-top:3px;font-size:9px;color:var(--muted)}
.v-note{margin:4px 0 0;font-size:10px;line-height:1.45;color:var(--amber);overflow-wrap:break-word}

/* Empty + footer */
.empty{
  max-width:var(--measure);margin:0 auto;padding:44px 24px 56px;
  font-size:12px;color:var(--muted);text-align:center;
}
.empty[hidden]{display:none}
.site-footer{border-top:1px solid var(--line);margin-top:48px}
.footer-inner{
  max-width:var(--measure);margin:0 auto;padding:16px 24px 40px;
  display:flex;justify-content:space-between;gap:12px 24px;flex-wrap:wrap;
  font-size:10px;color:var(--muted);
}
.footer-inner a:hover{color:var(--ink)}
.footer-links{display:flex;gap:14px;flex-wrap:wrap}
button:focus-visible,summary:focus-visible,a:focus-visible{
  outline:1px solid var(--ink-2);outline-offset:3px;
}

@media(max-width:980px){
  .verdicts{grid-template-columns:repeat(2,minmax(0,1fr))}
  .verdict:nth-child(-n+3){border-top:1px solid #1A1A1A}
  .verdict:nth-child(-n+2){border-top:0}
}
@media(max-width:760px){
  .top-inner{padding:13px 18px}
  .page{padding:0 18px}
  .hero{padding-top:40px}
  .stats{display:grid;grid-template-columns:1fr 1fr}
  .stat{border-right:0;border-bottom:1px solid var(--line);padding:9px 0}
  .stat:nth-child(odd){padding-right:12px}
  .stat:nth-child(even){padding-left:12px;border-left:1px solid var(--line)}
  .stat:nth-child(3),.stat:nth-child(4){border-bottom:0}
  .sec-head{flex-direction:column;align-items:flex-start;gap:2px}
  .sec-note{text-align:left}
  .filter-inner{padding:8px 18px}
  .filter-note{display:none}
  .matchup{grid-template-columns:1fr;gap:14px}
  .verdicts{grid-template-columns:1fr}
  .verdict:nth-child(-n+2){border-top:1px solid #1A1A1A}
  .verdict:first-child{border-top:0}
  .footer-inner{padding:14px 18px 32px}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.001ms !important;transition-duration:.001ms !important}
}
"""

JS = """
const grid = document.getElementById('grid');
const allCards = Array.from(grid.querySelectorAll('.card'));
const buttons = Array.from(document.querySelectorAll('.filter'));
const empty = document.getElementById('empty');
const note = document.getElementById('sort-note');

const NOTES = {
  'all': 'pair id',
  'all-wrong': 'worst brier',
  'confident': 'confident miss',
  'disagreements': 'most split'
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
  buttons.forEach(button => {
    const active = button.dataset.filter === filter;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  note.textContent = NOTES[filter] + ' · ' + list.length + '/' + allCards.length;
}

buttons.forEach(button => {
  button.addEventListener('click', () => apply(button.dataset.filter));
});
apply('all');
"""


def compute_kpis(data: dict) -> list[tuple[str, str]]:
    rows = data["leaderboard"]
    direct = next((row for row in rows if row["alias"] == "direct_7b"), None)
    standalone = [
        row
        for row in rows
        if row["brier"] is not None and "ensemble" not in row["alias"].lower()
    ]
    ensembles = [
        row
        for row in rows
        if row["brier"] is not None and "ensemble" in row["alias"].lower()
    ]
    best_standalone = min(standalone, key=lambda row: row["brier"]) if standalone else None
    best_ensemble = min(ensembles, key=lambda row: row["brier"]) if ensembles else None
    direct_accuracy = (
        f"{direct['accuracy'] * 100:.1f}%"
        if direct is not None and direct["accuracy"] is not None
        else "&mdash;"
    )
    return [
        (direct_accuracy, "direct-7b"),
        (
            f"{best_standalone['brier']:.4f}" if best_standalone else "&mdash;",
            "brier",
        ),
        (
            f"{best_ensemble['brier']:.4f}" if best_ensemble else "&mdash;",
            "blend",
        ),
        ("$0", "teacher"),
    ]


def build_page(data: dict, public_thumbs: bool = False) -> str:
    counts = data["counts"]
    model_count = len(data["models"])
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
    stats_html = "".join(
        f'<span class="stat"><b>{value}</b> {esc(label)}</span>'
        for value, label in compute_kpis(data)
    )

    colab_url = (
        "https://colab.research.google.com/github/Dachacho/yt-ab-model/blob/main/notebooks/demo.ipynb"
    )
    hf_url = "https://huggingface.co/mgeli2/yt-ab-qwen2.5-vl-7b-direct"
    github_url = "https://github.com/Dachacho/yt-ab-model"

    if public_thumbs:
        page_title = "yt-ab benchmark — 50 blind pairs · 17 models"
        description = (
            f"{counts['all']} blind YouTube packaging pairs scored by "
            f"{model_count} models."
        )
        brand_href = "./index.html"
        nav_html = (
            f'<a href="./demo.html">demo (203m)</a><span class="fsep" aria-hidden="true">·</span>'
            f'<a href="{colab_url}" target="_blank" rel="noopener">7b colab</a>'
            f'<span class="fsep" aria-hidden="true">·</span>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">weights</a>'
            f'<span class="fsep" aria-hidden="true">·</span>'
            f'<a href="{github_url}" target="_blank" rel="noopener">github</a>'
        )
        footer_links = (
            f'<a href="./demo.html">demo</a>'
            f'<a href="{colab_url}" target="_blank" rel="noopener">colab</a>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">weights</a>'
            f'<a href="{github_url}" target="_blank" rel="noopener">github</a>'
        )
    else:
        page_title = "yt-ab benchmark"
        description = (
            f"Local review of {counts['all']} blind A/B pairs and "
            f"{model_count} models."
        )
        brand_href = "#"
        nav_html = (
            f'<a href="{colab_url}" target="_blank" rel="noopener">7b colab</a>'
            f'<span class="fsep" aria-hidden="true">·</span>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">weights</a>'
            f'<span class="fsep" aria-hidden="true">·</span>'
            f'<a href="{github_url}" target="_blank" rel="noopener">github</a>'
        )
        footer_links = (
            f'<a href="{colab_url}" target="_blank" rel="noopener">colab</a>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">weights</a>'
            f'<a href="{github_url}" target="_blank" rel="noopener">github</a>'
        )

    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{esc(page_title)}</title>\n"
        f'<meta name="description" content="{esc(description)}">\n'
        '<meta name="color-scheme" content="dark">\n'
        '<meta name="theme-color" content="#0A0A0A">\n'
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;display=swap" rel="stylesheet">\n'
        f"<style>{CSS}</style>\n"
        "</head>\n<body>\n"
        '<header class="top">\n'
        '  <div class="top-inner">\n'
        f'    <a class="brand" href="{brand_href}">yt-ab</a>\n'
        f'    <nav class="links" aria-label="Primary">{nav_html}</nav>\n'
        "  </div>\n"
        "</header>\n"
        "<main>\n"
        '  <div class="page">\n'
        '    <section class="hero" aria-labelledby="page-title">\n'
        '      <h1 id="page-title">yt-ab benchmark</h1>\n'
        f'      <p class="hero-sub">{counts["all"]} blind pairs · {model_count} models</p>\n'
        f'      <div class="stats">{stats_html}</div>\n'
        "    </section>\n"
        f"{summary_html}\n"
        "  </div>\n"
        f"{filters_html}\n"
        '  <div class="page gallery">\n'
        f'    <div id="grid" class="grid">{cards_html}</div>\n'
        '    <div id="empty" class="empty" hidden>no pairs match this filter.</div>\n'
        "  </div>\n"
        "</main>\n"
        '<footer class="site-footer">\n'
        '  <div class="footer-inner">\n'
        f'    <span>yt-ab · {counts["all"]} blind pairs · thumbnails &copy; creators</span>\n'
        f'    <span class="footer-links">{footer_links}</span>\n'
        "  </div>\n"
        "</footer>\n"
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
