# YouTube A/B Packaging Dataset + RL Pipeline

End-to-end pipeline for building a YouTube thumbnail/title A/B dataset,
benchmarking frontier vision models blind, and post-training Qwen2.5-VL-3B for
packaging prediction.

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
| Dataset + audit | Complete |
| Blind frontier eval | Complete |
| GRPO on free T4 | **Not viable** (16 GB VRAM / runtime limits); kept for reference and L4/A100 |
| DPO on free T4 | Ready |
| Distilled SFT on free T4 | Ready; 137 distilled targets prepared and zipped |

### GRPO free-tier note

`notebooks/train_grpo.ipynb` was attempted on Google Colab's **free T4 tier** and
did **not complete** within the free-tier limits. It remains in the repo for
L4/A100 users and for reference, but free-tier users should use
`train_dpo.ipynb` and/or `train_sft.ipynb`.

## Dataset

Current snapshot:

- `data/train.jsonl` — **137** preference pairs
- `data/train_distilled.jsonl` — **137** GPT-6 Luna distilled SFT targets
- `data/vault.jsonl` — **50** held-out pairs
- `data/thumbs/` — **375** normalised YouTube `hqdefault` JPEGs (480x360)
- `yt_data.zip` — portable Colab archive (gitignored) containing train, vault,
  distilled targets, and thumbs

The pipeline supports the original ~400-pair target; the current snapshot has
137 train pairs. Re-run `scrape.py` to grow it, then re-run `distill_train.py`.

Regenerate:

```bash
.venv/bin/python scrape.py
.venv/bin/python audit.py
.venv/bin/python distill_train.py                 # writes train_distilled + re-zips yt_data.zip
```

`data/`, `*.jsonl`, `*.jpg`, `*.png`, and `*.zip` are gitignored; generated
artifacts stay local.

## How to run each stage

### Phase 1 — dataset

```bash
.venv/bin/python scrape.py
.venv/bin/python audit.py
open data/audit.html
```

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
   resumable), and re-zips `yt_data.zip` with the distilled file.

2. Upload the updated `yt_data.zip` to `My Drive/yt_ab_rl/yt_data.zip`.
3. Open `notebooks/train_sft.ipynb` in Colab with a **T4 GPU**.
4. Run top to bottom. Outputs go to `runs/{MODE}_sft/`.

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

| Run | Source file | Accuracy | Brier | Invalid | Status |
| --- | --- | ---: | ---: | ---: | --- |
| `raw_3b` | `results/raw_3b_preds.json` | TBD | TBD | TBD | Drop in |
| `grpo_3b` | `results/grpo_3b_preds.json` | n/a | n/a | n/a | Did not complete on free T4 |
| `dpo_3b` | `results/dpo_3b_preds.json` | TBD | TBD | TBD | Drop in |
| `sft_3b` | `results/sft_3b_preds.json` | TBD | TBD | TBD | Drop in after SFT |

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
│   └── train_sft.ipynb        # Phase 3c: distilled SFT (T4-safe)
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
