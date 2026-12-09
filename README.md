# YouTube A/B Packaging Dataset + RL Pipeline

End-to-end pipeline for building a YouTube thumbnail/title A/B dataset,
benchmarking frontier vision models blind, and post-training Qwen2.5-VL (3B and
7B) for packaging prediction.

## Pipeline at a glance

| Stage | Artifact | Purpose |
| --- | --- | --- |
| 1. Dataset | `scrape.py`, `audit.py` | Scrape channels, label BANGER/FLOP, pair videos, download thumbnails, audit the dataset |
| 2. Blind frontier eval | `eval_blind.py`, `build_eval_review.py` | Benchmark cheap vision models on `vault.jsonl` through OpenCode Go; render an interactive review |
| 3a. GRPO | `notebooks/train_grpo.ipynb` | GRPO reference path; **did not complete on the free Colab T4 tier** |
| 3b. DPO | `notebooks/train_dpo.ipynb` | T4-safe preference tuning on `train.jsonl` |
| 3c. Distilled SFT | `distill_train.py`, `notebooks/train_sft.ipynb` | Distil GPT-6 Luna targets from `train.jsonl`, then SFT on T4 |

## Status

| Phase | Status |
| --- | --- |
| Dataset + audit | Complete; `scrape.py` v2 crops letterbox bars, freezes the 50-pair vault, and scales to 600–1,000+ pairs |
| Blind frontier eval | Complete |
| GRPO on free T4 | **Not viable** (16 GB VRAM / runtime limits); 3B reference run kept (A-collapse) |
| DPO on 3B | Complete; 46.0% accuracy, but A-collapse on the raw base |
| Distilled SFT on 3B | Complete; 60.0% accuracy with balanced A/B picks |
| Distilled SFT on 7B | Complete; **76.0%** single-pass (0.1817 Brier) and **78.0%** swap-logit (0.1960 Brier) on the frozen 50-pair vault — beats **Qwen3.8 Flash** (71.4% / 0.1979) and ties **SubQ Savant 1.4 Free** (76.0%); +18.0% over raw 7B single-pass, +30.0% over unbiased raw 7B swap-logit |
| Stage 2 On-Policy DPO (7B) | Ready (`notebooks/train_dpo_onpolicy.ipynb`); mines real SFT 7B mistakes to push toward Haiku 5.5 (80%) / GPT-6 Luna (82%) |

### GRPO free-tier note

`notebooks/train_grpo.ipynb` was attempted on Google Colab's **free T4 tier** and
did **not complete** within the free-tier limits. It remains in the repo for
L4/A100 users and for reference, but free-tier users should use
`train_dpo.ipynb` and/or `train_sft.ipynb`.

## Dataset

Current snapshot:

- `data/train.jsonl` — **610** preference pairs (scalable to ~600–1,000+)
- `data/train_distilled.jsonl` — **610** GPT-6 Luna distilled SFT targets
- `data/vault.jsonl` — **50** held-out pairs (frozen across re-scrapes)
- `data/thumbs/` — **1,370** normalised YouTube `hqdefault` JPEGs (480×360
  canvas, black letterbox bars cropped)
- `yt_data.zip` — portable Colab archive (gitignored) containing train, vault,
  distilled targets, and thumbs

The pipeline supports ~600–1,000+ training pairs. `scrape.py` preserves the
original 50-pair `vault.jsonl` on re-runs, so the benchmark stays comparable as
the training set grows. Re-run `scrape.py` to add pairs, then re-run
`distill_train.py`; cached teacher labels are kept by content key, so only new
pairs are distilled.

Regenerate:

```bash
.venv/bin/python scrape.py
.venv/bin/python scrape.py --recrop-thumbs   # existing thumbs only, after a crop change
.venv/bin/python audit.py
.venv/bin/python distill_train.py            # writes train_distilled + re-zips yt_data.zip
```

`data/`, `*.jsonl`, `*.jpg`, `*.png`, and `*.zip` are gitignored; generated
artifacts stay local.

## How to run each stage

### Phase 1 — dataset

```bash
.venv/bin/python scrape.py               # scale via TRAIN_SIZE; freezes the 50-pair vault
.venv/bin/python scrape.py --recrop-thumbs   # re-crop existing thumbs after a crop change
.venv/bin/python audit.py
open data/audit.html
```

`scrape.py` downloads `hqdefault` thumbnails (4:3 canvas) and crops the black
letterbox bars before saving. The 50-pair `data/vault.jsonl` is preserved across
re-runs, so growing `train.jsonl` to ~600–1,000+ pairs does not disturb the
benchmark.

### Phase 2 — blind frontier benchmark

Requires `OPENCODE_API_KEY` in `.env`.

```bash
.venv/bin/python eval_blind.py
.venv/bin/python build_eval_review.py
open data/eval_review.html
```

### Phase 3a — GRPO (reference only)

`notebooks/train_grpo.ipynb` targets L4/A100. On a free T4 it does not complete.

### Phase 3b — DPO

1. Upload `yt_data.zip` to `My Drive/yt_ab_rl/yt_data.zip`.
2. Open `notebooks/train_dpo.ipynb` in Colab with a **T4 GPU**.
3. Run top to bottom. Outputs go to `runs/{MODE}_dpo/`.

### Phase 3c — distilled SFT

1. Run the teacher distillation:

   ```bash
   .venv/bin/python distill_train.py
   ```

   This reads `data/train.jsonl`, writes `data/train_distilled.jsonl` (async,
   resumable), and re-zips `yt_data.zip` with the distilled file. Cached teacher
   labels are kept by content key, so growing `train.jsonl` only distils the new
   pairs.

2. Upload the updated `yt_data.zip` to `My Drive/yt_ab_rl/yt_data.zip`.
3. Open `notebooks/train_sft.ipynb` in Colab with a **T4 GPU** (or L4/A100 for 7B).
4. Run top to bottom. Outputs go to `runs/{MODE}_sft_{MODEL_SIZE}/` (e.g., `runs/both_sft_7b/`).

The v2 notebook defaults to `MODEL_SIZE = "7b"` (set it to `"3b"` for the T4-safe
path) and:

- evaluates a fresh model-matched raw baseline (`raw_7b_preds.json`) instead of
  reusing the 3B GRPO baseline;
- trains at the model's matched image resolution with A/B swap augmentation and
  assistant-only loss masking;
- runs a double-pass flipped logit evaluation (`*_swap_preds.json`) to cancel
  position bias in the A/B prompt order.

## Results

### Frontier blind benchmark (local)

50 vault pairs, `eval_blind.py`:

| Model | Accuracy | Brier | N |
| --- | ---: | ---: | ---: |
| GPT-6 Luna | 82.0% | 0.1491 | 50 |
| Claude Haiku 5.5 | 80.0% | 0.1557 | 50 |
| SubQ Savant 1.4 Free | 76.0% | 0.1495 | 50 |
| Qwen3.8 Flash | 71.4% | 0.1979 | 49 |

Qwen's missing pair was blocked by its upstream image content filter.

### Post-training progression (Drive JSONs)

Drop the downloaded prediction files into [`results/`](results/) and update the
rows from each file's `metrics` block:

| Run | Source file | Accuracy | Brier | Invalid | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `raw_3b` | `results/raw_3b_preds.json` | TBD | TBD | TBD | Not yet dropped in |
| `grpo_3b` | `results/trained_3b_preds.json` | 52.0% | 0.3596 | 1 | **A-collapse** — 0/22 B recall (2 generations) |
| `dpo_3b` | `results/dpo_3b_preds.json` | 46.0% | 0.2667 | 5 | **A-collapse** — 0/22 B recall; DPO ran on the raw base with frozen vision |
| `sft_3b` | `results/sft_3b_preds.json` | 60.0% | 0.3037 | 0 | Balanced 28 A / 22 B picks; Brier is overconfident |
| `raw_7b` | `results/raw_7b_preds.json` | 58.0% | 0.3099 | 0 | Heavy **A-bias** — 45 A / 5 B picks (13.6% B recall) |
| `raw_7b_swap` | `results/raw_7b_swap_preds.json` | 48.0% | 0.3105 | 0 | Position-debiased baseline — 28 A / 22 B picks |
| `sft_7b` | `results/sft_7b_preds.json` | 76.0% | 0.1817 | 0 | Beats Qwen3.8 Flash on accuracy **and** Brier; ties SubQ Savant 1.4 Free (76.0%) |
| `sft_7b_swap` | `results/sft_7b_swap_preds.json` | 78.0% | 0.1960 | 0 | **Best local run** (39/50); beats Qwen3.8 Flash & SubQ Savant 1.4 Free; 81.4% on the 43/50 swap-consistent pairs |

The 3B numbers show the core failure mode: GRPO and DPO both collapse to nearly
always picking A (0/22 B recall), while SFT fixes the balance (28 A / 22 B) but
stays overconfident (Brier 0.3037 at 60.0%). Moving to 7B with distilled
teacher targets closes most of the gap. The raw 7B model is heavily A-biased
(45 A / 5 B; 13.6% B recall, 58.0%), and its position-debiased swap baseline
dips to 48.0% — the honest starting point. Distilled SFT then reaches 76.0%
single-pass (0.1817 Brier) and 78.0% swap-logit (0.1960 Brier), the best local
run: ahead of Qwen3.8 Flash (71.4% / 0.1979) and SubQ Savant 1.4 Free (76.0% /
0.1495) on accuracy, though the frontier leaders Haiku 5.5 (80%) and GPT-6 Luna
(82%) remain the target for Stage 2 on-policy DPO.

`results/README.md` lists the exact Drive paths and file names.

## Repo layout

```
.
├── scrape.py                  # Phase 1: scrape + thumbnails + pairs
├── audit.py                   # Phase 1: stats + sample HTML
├── eval_blind.py              # Phase 2: blind benchmark
├── build_eval_review.py       # Phase 2: interactive review HTML
├── distill_train.py           # Phase 3c: GPT-6 Luna teacher distillation + re-zip
├── notebooks/
│   ├── train_grpo.ipynb       # Phase 3a: GRPO (reference; not free-tier viable)
│   ├── train_dpo.ipynb        # Phase 3b: DPO (T4-safe)
│   ├── train_sft.ipynb        # Phase 3c: distilled SFT (T4-safe)
│   └── train_dpo_onpolicy.ipynb  # Stage 2: on-policy DPO (mines SFT 7B mistakes)
├── results/                   # drop-in folder for Drive *_preds.json
├── data/                      # gitignored: jsonl, thumbs, generated HTML/JSON
└── yt_data.zip                # gitignored: Colab upload archive
```

## Setup

```bash
uv venv .venv
source .venv/bin/activate
uv pip install yt-dlp aiohttp pillow pydantic openai python-dotenv certifi
```

Phase 2 and `distill_train.py` need `OPENCODE_API_KEY` in `.env`. Phase 3
notebooks install their own Colab dependencies in the first cell.

## Security

- `.env` is gitignored and should stay local.
- `data/` and `*.zip` are gitignored; no dataset or secrets are committed.
- Rotate any API key that has been pasted into a chat or notebook.
