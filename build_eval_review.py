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
        return '<span class="tag tag-free">FREE</span>'
    if is_local:
        return '<span class="tag tag-local">LOCAL</span>'
    return '<span class="tag tag-frontier">FRONTIER</span>'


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
    badge = '<span class="winner-flag">Winner</span>' if winner else ""
    source = thumb_source(thumb, public_thumbs)
    return f"""
        <div class="{classes}">
          <div class="side-top"><span class="side-label">Option {label}</span></div>
          <figure class="thumb">
            {badge}
            <img src="{esc(source)}" alt="Thumbnail {label}" loading="lazy">
          </figure>
          <h3>{esc(title)}</h3>
          <div class="side-views"><strong>{format_views(views)}</strong> views
            <span class="exact">({int(views):,})</span></div>
        </div>"""


def render_model(
    alias: str, prediction: dict, is_free: bool, is_local: bool
) -> str:
    tag = badge_html(is_free, is_local)

    if prediction.get("missing"):
        reason = esc(prediction.get("error", "")[:240])
        return f"""
        <div class="verdict is-missing">
          <div class="v-head">
            <span class="v-name">{esc(alias)}{tag}</span>
            <span class="v-pick">No prediction</span>
          </div>
          <p class="v-note">{reason}</p>
        </div>"""

    invalid = prediction.get("invalid") or prediction.get("pick") not in ("A", "B")
    confidence = prediction["confidence"] * 100
    thought = esc(prediction["thought"])
    if prediction.get("swap_note"):
        thought += f'\n<span class="swap-note">{esc(prediction["swap_note"])}</span>'
    endpoint = esc(prediction.get("endpoint", ""))
    gist = excerpt_text(prediction.get("thought", ""))

    if invalid:
        state = "is-invalid"
        pick_html = '<span class="v-pick">Invalid</span>'
    else:
        state = "is-correct" if prediction["correct"] else "is-wrong"
        mark = "✓" if prediction["correct"] else "✗"
        pick_html = (
            f'<span class="v-pick">{mark} {esc(prediction["pick"])} '
            f'<span class="v-conf">· {confidence:.0f}%</span></span>'
        )

    return f"""
        <details class="verdict {state}">
          <summary>
            <span class="v-name">{esc(alias)}{tag}</span>
            {pick_html}
            <span class="v-plus" aria-hidden="true"></span>
            <span class="v-excerpt">{gist}</span>
          </summary>
          <div class="v-thought">{thought}</div>
          <div class="v-meta">Brier {prediction['brier_error']:.4f}
            <span class="v-sep">·</span> {endpoint}</div>
        </details>"""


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
        tags.append('<span class="tag tag-bad">All models wrong</span>')
    if pair["disagreement"] > 1:
        tags.append('<span class="tag tag-muted">Disagreement</span>')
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
        <span class="card-id">Pair {esc(display_pair_id(pair['pair_id']))}</span>
        <span class="card-sep">&middot;</span>
        <span class="card-channel">{esc(pair['channel'])}</span>
        <span class="card-sep">&middot;</span>
        <span class="card-ratio">{pair['ratio']:.1f}&times; view ratio</span>
        <span class="card-tags">{tag_html}</span>
      </header>
      <div class="matchup">
        {render_side("A", pair["title_a"], pair["thumb_a"], pair["views_a"], pair["winner"] == "A", public_thumbs)}
        {render_side("B", pair["title_b"], pair["thumb_b"], pair["views_b"], pair["winner"] == "B", public_thumbs)}
      </div>
      <div class="verdicts-head">
        <h4>Model verdicts</h4>
        <span>{len(model_aliases)} models</span>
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
                <th>#</th><th>Model</th><th>Accuracy</th><th>Brier</th>
                <th>% A</th><th>% B</th><th>N</th><th>Err</th>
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
        f'<th class="c-model">{esc(alias)}{badge_html(alias in free_aliases, alias in local_aliases)}</th>'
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
              <tr><th class="c-channel">Channel</th><th class="num">Pairs</th>{header}</tr>
            </thead>
            <tbody>{''.join(body)}</tbody>
          </table>
        </div>
      </div>"""


def render_summary(data: dict) -> str:
    counts = data["counts"]
    return f"""
    <section class="standings" aria-labelledby="leaderboard-title">
      <div class="section-head">
        <div>
          <div class="section-label">01 / Standings</div>
          <h2 id="leaderboard-title">Leaderboard</h2>
        </div>
        <div class="section-note">{len(data['models'])} models · accuracy, then Brier</div>
      </div>
      {render_leaderboard(data['leaderboard'])}
      <p class="table-note">{counts['predictions']} predictions across {counts['all']} pairs
        · LOCAL marks our Qwen2.5-VL &amp; SigLIP runs · {counts['errors']} missing</p>
    </section>
    <section class="channels" aria-labelledby="matrix-title">
      <div class="section-head">
        <div>
          <div class="section-label">02 / Channel matrix</div>
          <h2 id="matrix-title">Per-channel accuracy</h2>
        </div>
        <div class="section-note">{len(data['channel_rows'])} channels × {len(data['models'])} models</div>
      </div>
      {render_channel_table(data['channel_rows'], data['models'], data['free_aliases'], data['local_aliases'])}
      <div class="legend" aria-label="Accuracy tone legend">
        <span><i class="sw-hi"></i>High &ge; 67%</span>
        <span><i class="sw-mid"></i>Mid 50&ndash;66%</span>
        <span><i class="sw-lo"></i>Low &lt; 50%</span>
        <span class="legend-note">n beside each score</span>
      </div>
    </section>"""


def render_filters(data: dict) -> str:
    counts = data["counts"]
    return f"""
    <div class="filter-bar">
      <div class="filter-inner">
        <div class="filter-tabs" role="group" aria-label="Filter pairs">
          <button class="filter active" data-filter="all" aria-pressed="true">All Pairs <span class="filter-count">{counts['all']}</span></button>
          <button class="filter" data-filter="all-wrong" aria-pressed="false">All Wrong <span class="filter-count">{counts['all_wrong']}</span></button>
          <button class="filter" data-filter="confident" aria-pressed="false">Confident Misses <span class="filter-count">{counts['confident']}</span></button>
          <button class="filter" data-filter="disagreements" aria-pressed="false">Disagreements <span class="filter-count">{counts['disagreements']}</span></button>
        </div>
        <div class="filter-status"><span class="filter-note" id="sort-note">All vault pairs, ordered by pair ID.</span></div>
      </div>
    </div>"""


# --- Page shell ------------------------------------------------------------

CSS = """
:root{
  color-scheme: light;
  --paper:#F6F4EF;
  --surface:#FFFFFF;
  --recessed:#EFECE4;
  --ink:#141413;
  --ink-2:#5C5A54;
  --hair:#DFDBD0;
  --hair-soft:#ECE9E0;
  --accent:#C81E1E;
  --forest:#116342;
  --forest-bg:#E9F5EE;
  --rust:#B42318;
  --rust-bg:#FEF2F2;
  --ochre:#8A4B08;
  --ochre-bg:#FDF6E9;
  --serif:'Instrument Serif', Georgia, 'Times New Roman', serif;
  --sans:'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --mono:'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}
*,*::before,*::after{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{
  margin:0;background:var(--paper);color:var(--ink);
  font-family:var(--sans);font-size:14px;line-height:1.55;
  -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;
}
::selection{background:var(--ink);color:var(--paper)}
a{color:inherit;text-decoration:none}
button{font:inherit;color:inherit}
img{max-width:100%}
.page{max-width:1180px;margin:0 auto;padding:0 28px}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.dim{color:var(--ink-2)}

/* Masthead */
.masthead{border-bottom:1px solid var(--hair);background:var(--paper)}
.masthead-inner{
  max-width:1180px;margin:0 auto;padding:16px 28px;
  display:flex;align-items:center;justify-content:space-between;gap:24px;
}
.brand{
  font-family:var(--mono);font-size:11px;font-weight:500;
  letter-spacing:.14em;text-transform:uppercase;white-space:nowrap;color:var(--ink);
}
.brand .slash{color:var(--accent);margin:0 .18em}
.masthead-links{display:flex;align-items:center;gap:22px;flex-wrap:wrap;justify-content:flex-end}
.masthead-links a{
  font-size:12.5px;color:var(--ink-2);padding-bottom:2px;
  border-bottom:1px solid transparent;
  transition:color .15s ease,border-color .15s ease;
}
.masthead-links a:hover{color:var(--ink);border-bottom-color:var(--ink)}
.masthead-links a.nav-demo{color:var(--ink);border-bottom-color:var(--accent)}
.masthead-links a.nav-demo:hover{color:var(--accent)}

/* Editorial hero */
.hero{padding:64px 0 0}
.eyebrow{
  display:flex;align-items:center;gap:12px;
  font-family:var(--mono);font-size:9.5px;letter-spacing:.16em;
  text-transform:uppercase;color:var(--ink-2);
}
.eyebrow::before{content:"";width:26px;height:1px;background:var(--ink)}
h1{
  font-family:var(--serif);font-weight:400;
  font-size:clamp(44px,6.4vw,72px);line-height:.98;letter-spacing:-.025em;
  margin:20px 0 0;max-width:1000px;
}
h1 em{font-style:italic}
.hero-sub{max-width:780px;margin:18px 0 0;color:var(--ink-2);font-size:15px;line-height:1.6}
.hero-meta{
  display:flex;flex-wrap:wrap;margin-top:24px;
  font-family:var(--mono);font-size:9px;letter-spacing:.1em;
  text-transform:uppercase;color:var(--ink-2);
}
.hero-meta span{padding:0 14px;border-left:1px solid var(--hair);line-height:1.4}
.hero-meta span:first-child{padding-left:0;border-left:0}
.kpis{
  display:grid;grid-template-columns:repeat(4,1fr);
  margin-top:40px;border-top:1px solid var(--ink);border-bottom:1px solid var(--hair);
}
.kpi{padding:20px 24px 22px 0;border-right:1px solid var(--hair)}
.kpi:not(:first-child){padding-left:24px}
.kpi:last-child{border-right:0;padding-right:0}
.kpi-value{
  font-family:var(--mono);font-size:23px;font-weight:500;line-height:1;
  letter-spacing:-.03em;font-variant-numeric:tabular-nums;
}
.kpi-label{
  margin-top:8px;font-family:var(--mono);font-size:9px;
  letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2);
}

/* Sections */
.section-head{
  display:flex;align-items:flex-start;justify-content:space-between;gap:32px;
  margin:64px 0 18px;padding-top:14px;border-top:1px solid var(--ink);
}
.section-label{
  font-family:var(--mono);font-size:10px;letter-spacing:.09em;
  text-transform:uppercase;color:var(--ink-2);
}
.section-head h2{
  font-family:var(--serif);font-weight:400;letter-spacing:-.01em;
  font-size:clamp(26px,3vw,34px);line-height:1.06;margin:7px 0 0;
}
.section-note{
  margin:4px 0 0;max-width:42ch;text-align:right;
  color:var(--ink-2);font-size:12.5px;line-height:1.55;
}

/* Tables */
.table-panel{
  border:1px solid var(--hair);border-radius:6px;background:var(--surface);
  overflow:hidden;
}
.table-scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:12.5px}
thead th{
  font-family:var(--mono);font-size:8.5px;font-weight:500;letter-spacing:.1em;
  text-transform:uppercase;color:var(--ink-2);text-align:right;
  padding:12px 14px;border-bottom:1px solid var(--hair);
  white-space:nowrap;background:var(--surface);
}
thead th:first-child{text-align:left}
tbody td{
  padding:11px 14px;border-bottom:1px solid var(--hair-soft);
  text-align:right;white-space:nowrap;vertical-align:middle;
}
tbody td:first-child{text-align:left}
tbody tr:last-child td{border-bottom:0}
tbody tr{transition:background .12s ease}
tbody tr:hover{background:#FAF8F4}
.leaderboard{table-layout:fixed;min-width:820px}
.leaderboard th:first-child,.leaderboard td:first-child{
  width:56px;padding-left:16px;text-align:left;
}
.leaderboard th:nth-child(2),.leaderboard td:nth-child(2){text-align:left}
.leaderboard th:nth-child(3),.leaderboard td:nth-child(3){width:190px}
.leaderboard th:nth-child(4),.leaderboard td:nth-child(4){width:92px}
.leaderboard th:nth-child(5),.leaderboard td:nth-child(5),
.leaderboard th:nth-child(6),.leaderboard td:nth-child(6){width:76px}
.leaderboard th:nth-child(7),.leaderboard td:nth-child(7),
.leaderboard th:nth-child(8),.leaderboard td:nth-child(8){width:60px}
.rank{font-family:var(--mono);font-size:10.5px;color:var(--ink-2)}
.model-name{font-weight:600;font-size:12.5px;letter-spacing:-.005em}
tbody tr.is-local td:first-child{box-shadow:inset 3px 0 0 var(--forest)}
.tag{
  display:inline-block;margin-left:6px;font-family:var(--mono);
  font-size:7.5px;font-weight:500;letter-spacing:.1em;line-height:1.5;
  border:1px solid currentColor;border-radius:3px;padding:1px 4px;
  vertical-align:1px;text-transform:uppercase;
}
.tag-local{color:var(--forest)}
.tag-free{color:var(--ochre)}
.tag-frontier{color:var(--ink-2)}
.acc{display:inline-flex;align-items:center;gap:10px;justify-content:flex-end}
.acc-track{
  width:76px;height:3px;background:var(--recessed);border-radius:1px;
  overflow:hidden;flex:0 0 auto;
}
.acc-fill{display:block;height:100%;background:var(--ink);opacity:.42}
.acc-fill.is-local{background:var(--forest);opacity:.9}
.acc-val{
  font-family:var(--mono);font-size:11.5px;font-variant-numeric:tabular-nums;
  min-width:48px;text-align:right;
}
.table-note{
  margin:11px 0 0;font-family:var(--mono);font-size:9.5px;
  letter-spacing:.02em;color:var(--ink-2);
}

/* Channel matrix */
.matrix th.c-channel{
  position:sticky;left:0;z-index:2;text-align:left;
  background:var(--surface);min-width:158px;
}
.matrix th.c-model{font-size:7.5px;letter-spacing:.04em;padding:10px 6px;text-align:center}
.matrix th.c-model .tag{display:block;margin:3px 0 0;border:0;padding:0;font-size:7px;opacity:.85}
.matrix td{padding:8px 6px;text-align:center}
.matrix td.c-channel{
  text-align:left;font-weight:600;font-size:11.5px;position:sticky;left:0;
  background:var(--surface);border-right:1px solid var(--hair);
  z-index:1;min-width:158px;
}
.matrix tbody tr:hover td.c-channel{background:#FAF8F4}
.cell-hi{background:var(--forest-bg)}
.cell-mid{background:var(--recessed)}
.cell-lo{background:var(--rust-bg)}
.cell-acc{font-family:var(--mono);font-size:10px;font-variant-numeric:tabular-nums}
.cell-n{font-family:var(--mono);font-size:8px;color:var(--ink-2);margin-left:3px}
.legend{
  display:flex;flex-wrap:wrap;gap:18px;margin-top:12px;
  font-family:var(--mono);font-size:9px;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink-2);
}
.legend span{display:inline-flex;align-items:center;gap:7px}
.legend i{width:10px;height:10px;display:inline-block;border:1px solid var(--hair)}
.legend .sw-hi{background:var(--forest-bg)}
.legend .sw-mid{background:var(--recessed)}
.legend .sw-lo{background:var(--rust-bg)}
.legend .legend-note{color:var(--ink-2);opacity:.8}

/* Sticky filter bar */
.filter-bar{
  position:sticky;top:0;z-index:30;margin-top:64px;
  background:rgba(246,244,239,.92);
  -webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px);
  border-top:1px solid var(--hair);border-bottom:1px solid var(--hair);
}
.filter-inner{
  max-width:1180px;margin:0 auto;padding:12px 28px;
  display:flex;align-items:center;justify-content:space-between;
  gap:16px 24px;flex-wrap:wrap;
}
.filter-tabs{
  display:inline-flex;border:1px solid var(--ink);border-radius:4px;
  overflow:hidden;background:var(--surface);
}
.filter{
  appearance:none;border:0;border-left:1px solid var(--hair);
  background:transparent;padding:8px 14px;cursor:pointer;
  font-family:var(--mono);font-size:9px;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink-2);
  transition:background .12s ease,color .12s ease;
}
.filter:first-child{border-left:0}
.filter:hover{background:#FAF8F4;color:var(--ink)}
.filter.active{background:var(--ink);color:var(--paper)}
.filter-count{margin-left:5px;font-size:8px;opacity:.55}
.filter.active .filter-count{opacity:.7}
.filter-note{
  margin:0;font-family:var(--mono);font-size:9.5px;
  letter-spacing:.02em;color:var(--ink-2);
}

/* Gallery */
.gallery{padding:34px 0 8px}
.grid{display:block}
.card{
  background:var(--surface);border:1px solid var(--hair);border-radius:6px;
  padding:22px 24px 24px;
}
.card + .card{margin-top:22px}
.card-head{
  display:flex;align-items:center;gap:10px;flex-wrap:wrap;
  padding-bottom:14px;border-bottom:1px solid var(--hair);
  font-family:var(--mono);font-size:9px;letter-spacing:.1em;
  text-transform:uppercase;color:var(--ink-2);
}
.card-id{color:var(--ink);font-weight:500}
.card-sep{color:var(--hair)}
.card-channel{color:var(--ink)}
.card-ratio{color:var(--ink-2)}
.card-tags{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}
.card-tags .tag{
  margin-left:0;font-size:7px;letter-spacing:.1em;padding:2px 5px;
  border-color:var(--ochre);color:var(--ochre);background:var(--ochre-bg);
}
.card-tags .tag-muted{border-color:var(--hair);color:var(--ink-2);background:var(--recessed)}

.matchup{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin-top:16px}
.side{min-width:0}
.side-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:7px}
.side-label{
  font-family:var(--mono);font-size:9px;letter-spacing:.14em;
  text-transform:uppercase;color:var(--ink-2);
}
.side.is-winner .side-label{color:var(--forest)}
.thumb{
  position:relative;margin:0;aspect-ratio:16/9;overflow:hidden;
  border:1px solid var(--hair);border-radius:4px;background:var(--recessed);
}
.side.is-winner .thumb{border-color:var(--forest);box-shadow:0 0 0 1px var(--forest)}
.thumb img{width:100%;height:100%;object-fit:cover;display:block}
.winner-flag{
  position:absolute;top:0;left:0;z-index:2;
  background:var(--forest);color:#fff;font-family:var(--mono);
  font-size:8px;letter-spacing:.14em;text-transform:uppercase;
  padding:4px 7px;border-radius:0 0 4px 0;
}
.side h3{
  margin:10px 0 4px;font-size:14px;line-height:1.4;
  font-weight:600;letter-spacing:-.005em;
}
.side-views{
  font-family:var(--mono);font-size:10px;color:var(--ink-2);
  font-variant-numeric:tabular-nums;
}
.side-views strong{color:var(--ink);font-weight:500;font-size:11px}
.side-views .exact{color:var(--ink-2);opacity:.75;margin-left:4px}

/* Model verdicts */
.verdicts-head{
  display:flex;align-items:baseline;justify-content:space-between;gap:12px;
  margin:22px 0 0;padding-top:12px;border-top:1px solid var(--ink);
}
.verdicts-head h4{
  margin:0;font-family:var(--mono);font-size:9px;font-weight:500;
  letter-spacing:.14em;text-transform:uppercase;color:var(--ink-2);
}
.verdicts-head span{
  font-family:var(--mono);font-size:8.5px;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink-2);
}
.verdicts{
  display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
  column-gap:30px;margin-top:0;
}
.verdict{border-top:1px solid var(--hair-soft);padding:9px 0 10px;min-width:0}
.verdicts > .verdict:nth-child(-n+3){border-top:0}
.verdict summary{
  display:grid;grid-template-columns:minmax(0,1fr) auto 9px;
  align-items:center;gap:2px 8px;cursor:pointer;list-style:none;
}
.verdict summary::-webkit-details-marker{display:none}
.verdict summary::marker{content:""}
.v-name{
  display:flex;align-items:center;min-width:0;
  font-family:var(--mono);font-size:10px;font-weight:500;color:var(--ink);
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
}
.v-name .tag{flex:0 0 auto;margin-left:5px;font-size:7px;padding:0 3px}
.v-pick{
  font-family:var(--mono);font-size:10px;font-weight:500;
  font-variant-numeric:tabular-nums;white-space:nowrap;color:var(--ink-2);
}
.is-correct .v-pick{color:var(--forest)}
.is-wrong .v-pick{color:var(--rust)}
.is-invalid .v-pick,.is-missing .v-pick{color:var(--ochre)}
.v-conf{opacity:.75}
.v-plus{position:relative;width:9px;height:9px;justify-self:end}
.v-plus::before,.v-plus::after{
  content:"";position:absolute;background:var(--ink-2);
  transition:transform .15s ease;
}
.v-plus::before{top:4px;left:0;width:9px;height:1px}
.v-plus::after{top:0;left:4px;width:1px;height:9px}
details[open] .v-plus::after{transform:scaleY(0)}
.v-excerpt{
  grid-column:1/-1;margin-top:2px;font-size:11px;line-height:1.45;
  color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
details[open] .v-excerpt{display:none}
.v-thought{
  margin:7px 0 0;padding:0 0 0 10px;border-left:1px solid var(--hair);
  font-size:11px;line-height:1.55;color:var(--ink-2);
  white-space:pre-wrap;overflow-wrap:break-word;
}
.v-meta{
  margin-top:5px;font-family:var(--mono);font-size:8px;
  letter-spacing:.05em;text-transform:uppercase;color:var(--ink-2);opacity:.8;
}
.v-sep{margin:0 4px}
.swap-note{
  display:block;margin-top:4px;font-family:var(--mono);
  font-size:8.5px;color:var(--ink-2);opacity:.8;
}
.v-head{display:flex;align-items:baseline;justify-content:space-between;gap:8px}
.v-note{
  margin:5px 0 0;font-size:11px;line-height:1.45;
  color:var(--ochre);overflow-wrap:break-word;
}

/* Empty + footer */
.empty{
  max-width:1180px;margin:0 auto;padding:56px 28px 72px;
  font-family:var(--serif);font-size:24px;font-style:italic;
  color:var(--ink-2);text-align:center;
}
.empty[hidden]{display:none}
.site-footer{border-top:1px solid var(--ink);margin-top:56px;background:var(--paper)}
.footer-inner{
  max-width:1180px;margin:0 auto;padding:22px 28px 0;
  display:flex;justify-content:space-between;gap:18px;flex-wrap:wrap;
}
.footer-brand{
  font-family:var(--mono);font-size:9px;letter-spacing:.14em;
  text-transform:uppercase;color:var(--ink);
}
.footer-brand .slash{color:var(--accent);margin:0 .18em}
.footer-meta{
  display:flex;flex-direction:column;gap:4px;text-align:right;
  font-family:var(--mono);font-size:9px;letter-spacing:.03em;color:var(--ink-2);
}
.footer-meta a{border-bottom:1px solid var(--hair);padding-bottom:1px}
.footer-meta a + a{margin-left:12px}
.footer-meta a:hover{border-bottom-color:var(--ink);color:var(--ink)}
.footer-note{
  max-width:1180px;margin:0 auto;padding:14px 28px 40px;
  font-size:10.5px;line-height:1.6;color:var(--ink-2);
}

button:focus-visible,summary:focus-visible,a:focus-visible{
  outline:2px solid var(--accent);outline-offset:2px;
}

@media (max-width:1040px){
  .verdicts{grid-template-columns:repeat(2,minmax(0,1fr))}
  .verdicts > .verdict:nth-child(-n+3){border-top:1px solid var(--hair-soft)}
  .verdicts > .verdict:nth-child(-n+2){border-top:0}
}
@media (max-width:820px){
  .hero{padding-top:48px}
  .kpis{grid-template-columns:1fr 1fr}
  .kpi{padding:16px 18px 18px 0}
  .kpi:nth-child(2){border-right:0;padding-right:0}
  .kpi:nth-child(3),.kpi:nth-child(4){border-top:1px solid var(--hair)}
  .kpi:nth-child(3){padding-left:0}
  .kpi:nth-child(4){padding-left:18px}
  .section-head{flex-direction:column;align-items:flex-start;gap:6px}
  .section-note{text-align:left}
  .matchup{grid-template-columns:1fr;gap:22px}
}
@media (max-width:700px){
  .page{padding:0 18px}
  .masthead-inner{padding:12px 18px;flex-wrap:wrap;gap:10px}
  .masthead-links{width:100%;justify-content:flex-start;gap:16px}
  .hero-meta{gap:6px 18px}
  .hero-meta span{padding:0;border-left:0}
  .kpi-value{font-size:20px}
  .card{padding:18px 16px 20px}
  .verdicts{grid-template-columns:1fr}
  .verdicts > .verdict:nth-child(-n+2){border-top:1px solid var(--hair-soft)}
  .verdicts > .verdict:first-child{border-top:0}
  .filter-inner{padding:10px 18px}
  .filter-tabs{width:100%;overflow-x:auto}
  .filter{flex:1 0 auto;padding:8px 10px;font-size:8px}
  .footer-inner{padding:20px 18px 0}
  .footer-meta{text-align:left}
  .footer-note{padding:12px 18px 32px}
  .empty{padding:40px 18px 56px}
}
@media (prefers-reduced-motion:reduce){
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
  buttons.forEach(button => {
    const active = button.dataset.filter === filter;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  note.textContent = NOTES[filter] + ' Showing ' + list.length + ' pair' + (list.length === 1 ? '.' : 's.');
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
        (direct_accuracy, "Direct 7B accuracy"),
        (
            f"{best_standalone['brier']:.4f}" if best_standalone else "&mdash;",
            "Best standalone Brier",
        ),
        (
            f"{best_ensemble['brier']:.4f}" if best_ensemble else "&mdash;",
            "Ensemble Brier",
        ),
        ("$0", "Teacher cost"),
    ]


def build_page(data: dict, public_thumbs: bool = False) -> str:
    generated = __import__("time").strftime("%Y-%m-%d %H:%M UTC", __import__("time").gmtime())
    year = __import__("time").strftime("%Y", __import__("time").gmtime())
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
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{esc(label)}</div></div>'
        for value, label in compute_kpis(data)
    )

    colab_url = (
        "https://colab.research.google.com/github/Dachacho/yt-ab-model/blob/main/notebooks/demo.ipynb"
    )
    hf_url = "https://huggingface.co/mgeli2/yt-ab-qwen2.5-vl-7b-direct"
    github_url = "https://github.com/Dachacho/yt-ab-model"

    if public_thumbs:
        page_title = "YouTube A/B Packaging Benchmark — 50 Blind Pairs, 17 Models"
        description = (
            "A curated review of 50 frozen blind YouTube thumbnail and title pairs, "
            "scored by 17 models: frontier vision-language systems against a "
            "teacher-free local 7B."
        )
        brand_href = "./index.html"
        nav_html = (
            f'<a class="nav-demo" href="./demo.html">Live Browser Demo (203M) '
            f'<span aria-hidden="true">&rarr;</span></a>'
            f'<a href="{colab_url}" target="_blank" rel="noopener">Direct 7B (Colab)</a>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">HF Weights</a>'
            f'<a href="{github_url}" target="_blank" rel="noopener">GitHub</a>'
        )
        footer_links = (
            f'<a href="./demo.html">Live demo</a>'
            f'<a href="{colab_url}" target="_blank" rel="noopener">Colab</a>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">Weights</a>'
            f'<a href="{github_url}" target="_blank" rel="noopener">Source</a>'
        )
    else:
        page_title = "Blind A/B Benchmark Review"
        description = (
            f"Local review of {counts['all']} frozen blind A/B pairs and "
            f"{model_count} models."
        )
        brand_href = "#"
        nav_html = (
            f'<a class="nav-demo" href="{colab_url}" target="_blank" rel="noopener">'
            f'Run Direct 7B (Colab) <span aria-hidden="true">&rarr;</span></a>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">HF Weights</a>'
            f'<a href="{github_url}" target="_blank" rel="noopener">GitHub</a>'
        )
        footer_links = (
            f'<a href="{colab_url}" target="_blank" rel="noopener">Colab</a>'
            f'<a href="{hf_url}" target="_blank" rel="noopener">Weights</a>'
            f'<a href="{github_url}" target="_blank" rel="noopener">Source</a>'
        )

    hero_sub = (
        f"{counts['all']} frozen blind pairs · {model_count} models · "
        "frontier VLMs vs. teacher-free local 7B"
    )

    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{esc(page_title)}</title>\n"
        f'<meta name="description" content="{esc(description)}">\n'
        '<meta name="color-scheme" content="light">\n'
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&amp;family=JetBrains+Mono:wght@400;500;600&amp;family=Plus+Jakarta+Sans:wght@400;500;600;700;800&amp;display=swap" rel="stylesheet">\n'
        f"<style>{CSS}</style>\n"
        "</head>\n<body>\n"
        '<nav class="masthead" aria-label="Primary">\n'
        '  <div class="masthead-inner">\n'
        f'    <a class="brand" href="{brand_href}">YT <span class="slash">/</span> AB LAB</a>\n'
        f'    <div class="masthead-links">{nav_html}</div>\n'
        "  </div>\n"
        "</nav>\n"
        "<main>\n"
        '  <div class="page">\n'
        '    <section class="hero" aria-labelledby="page-title">\n'
        '      <div class="eyebrow">Blind A/B study · frozen vault</div>\n'
        '      <h1 id="page-title">YouTube A/B Packaging <em>Benchmark</em></h1>\n'
        f'      <p class="hero-sub">{esc(hero_sub)}</p>\n'
        '      <div class="hero-meta">\n'
        f"        <span>Archive {year}</span>\n"
        f"        <span>{counts['all'] * 2} thumbnails</span>\n"
        f"        <span>{counts['predictions']} predictions</span>\n"
        f"        <span>{counts['errors']} missing</span>\n"
        "      </div>\n"
        f'      <div class="kpis">{kpi_html}</div>\n'
        "    </section>\n"
        f"{summary_html}\n"
        "  </div>\n"
        f"{filters_html}\n"
        '  <div class="page gallery">\n'
        f'    <div id="grid" class="grid">{cards_html}</div>\n'
        '    <div id="empty" class="empty" hidden>No pairs match this filter.</div>\n'
        "  </div>\n"
        "</main>\n"
        '<footer class="site-footer">\n'
        '  <div class="footer-inner">\n'
        '    <div class="footer-brand">YT <span class="slash">/</span> AB LAB · Blind packaging benchmark</div>\n'
        '    <div class="footer-meta">\n'
        f"      <span>Generated {esc(generated)}</span>\n"
        f"      <span>{footer_links}</span>\n"
        "    </div>\n"
        "  </div>\n"
        '  <p class="footer-note">Frozen vault, blind labels, no leakage. Thumbnails are served '
        "from YouTube's public CDN and remain the property of their original creators; "
        "they appear here only for research review.</p>\n"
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
