# YouTube A/B Packaging Dataset + RL Pipeline

[![Interactive Benchmark](https://img.shields.io/badge/Live%20Benchmark-17%20Models%20%28GitHub%20Pages%29-10B981?style=flat-square)](https://dachacho.github.io/yt-ab-model/)
[![Live Browser Demo](https://img.shields.io/badge/Live%20Browser%20Demo-SigLIP%20203M%20%C2%B7%2070%25%20%C2%B7%20%240-34D399?style=flat-square)](https://dachacho.github.io/yt-ab-model/demo.html)
[![Hugging Face LoRA](https://img.shields.io/badge/HF%20Weights-Direct%207B%20%2882%25%29-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/mgeli2/yt-ab-qwen2.5-vl-7b-direct)
[![Open Demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dachacho/yt-ab-model/blob/main/notebooks/demo.ipynb)

End-to-end pipeline for building a YouTube thumbnail/title A/B dataset,
benchmarking frontier vision models blind, and post-training Qwen2.5-VL (3B and
7B) for packaging prediction.

- **Interactive 17-model benchmark explorer (live, $0):** [dachacho.github.io/yt-ab-model](https://dachacho.github.io/yt-ab-model/) — browse all 50 blind test pairs across frontier & local models (`docs/index.html`)
- **Live Browser Demo — SigLIP 203M · 70%, $0 in-browser:** [dachacho.github.io/yt-ab-model/demo.html](https://dachacho.github.io/yt-ab-model/demo.html) — runs the **lightweight 203M SigLIP + 6.5 KB linear head** entirely client-side (**70.0%** vault accuracy / **0.1663** Brier), with zero backend and no image uploads. **This is not the 82% Direct 7B model** — for the flagship, use the Colab notebook below.
- **Open Direct 7B LoRA weights (live, $0):** [huggingface.co/mgeli2/yt-ab-qwen2.5-vl-7b-direct](https://huggingface.co/mgeli2/yt-ab-qwen2.5-vl-7b-direct) (**82.0%** accuracy / **0.1415** Brier, trained teacher-free)
- **Full 82% Direct 7B Gradio demo ($0 on Colab/Kaggle T4):** open [`notebooks/demo.ipynb`](notebooks/demo.ipynb) and hit Run All
- **Local Gradio UI:** run `app.py` locally with the bundled 6.5 KB `models/siglip_head.npz` (or on a GPU with `DEMO_BACKEND=direct7b`)

## Pipeline at a glance

| Stage | Artifact | Purpose |
| --- | --- | --- |
| 1. Dataset | `scrape.py`, `scrape_bulk.py`, `audit.py` | Scrape channels, age-match BANGER/FLOP pairs, crop thumbnails, audit the dataset |
| 2. Blind frontier eval | `eval_blind.py`, `build_eval_review.py` | Benchmark frontier vision models on `vault.jsonl`; render an interactive 17-model review |
| 3a. GRPO | `notebooks/train_grpo.ipynb` | GRPO reference path; **did not complete on the free Colab T4 tier** |
| 3b. DPO | `notebooks/train_dpo.ipynb`, `notebooks/train_dpo_onpolicy.ipynb` | Preference tuning on `train.jsonl` and Stage-2 on-policy DPO (Kaggle T4) |
| 3c. Distilled SFT | `distill_train.py`, `notebooks/train_sft.ipynb` | Distil GPT-6 Luna targets from `train.jsonl`, then SFT on T4 |
| 4. Teacher-free Direct Scorers | `train_fast_scorer.py`, `notebooks/train_direct_7b.ipynb` | $0 teacher-free pairwise win-probability training on `train_bulk.jsonl` (SigLIP on M1 + Direct 7B on Kaggle T4) |

## Status

| Phase | Status |
| --- | --- |
| Dataset + bulk age-matched scrape | Complete; **2,047** age-matched bulk pairs across 81 channels + **610** distilled pairs, with the 50-pair vault frozen |
| Blind frontier eval | Complete |
| GRPO on free T4 | **Not viable** (16 GB VRAM / runtime limits); 3B reference run kept (A-collapse) |
| DPO on 3B | Complete; 46.0% accuracy, A-collapse on raw base |
| Distilled SFT on 3B | Complete; 60.0% accuracy with balanced A/B picks |
| Distilled SFT on 7B | Complete; **76.0%** single-pass (0.1817 Brier) and **78.0%** swap-logit (0.1960 Brier) — beats **Qwen3.8 Flash** and **SubQ Savant 1.4 Free** |
| Fast SigLIP scorer (203M, M1) | Complete; **70.0%** standalone (**0.1663** Brier, $0 no-LLM) and **80.0%** (`70/30` blend with SFT 7B) |
| **Direct 7B (teacher-free, Kaggle T4)** | **Complete — #1 overall!** **82.0%** single-pass (**0.1415** Brier, +28.0% over raw direct 7B) and **80.0%** swap (**0.1425** Brier) — ties **GPT-6 Luna** on accuracy and beats **every frontier model** on Brier with $0 teacher cost; Direct+SFT blend hits **82.0% / 0.1138 Brier** |

### GRPO free-tier note

`notebooks/train_grpo.ipynb` was attempted on Google Colab's **free T4 tier** and
did **not complete** within the free-tier limits. It remains in the repo for
L4/A100 users and for reference, but free-tier users should use
`train_dpo.ipynb` and/or `train_sft.ipynb`.

## Dataset

Current snapshot:

- `data/train_bulk.jsonl` — **2,047** age-matched preference pairs across **81 channels** ($0, no teacher)
- `data/train.jsonl` — **610** preference pairs
- `data/train_distilled.jsonl` — **610** GPT-6 Luna distilled SFT targets
- `data/vault.jsonl` — **50** held-out pairs (frozen across all re-scrapes)
- `data/thumbs/` — **4,870** normalised YouTube JPEGs (letterbox black bars cropped to 16:9)
- `yt_data.zip` / `yt_data_bulk.zip` — portable Colab/Kaggle archives (gitignored)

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

### Phase 4 — teacher-free direct scoring ($0 API cost)

1. Scrape age-matched bulk pairs (preserves `data/vault.jsonl` and zips `yt_data_bulk.zip`):

   ```bash
   .venv/bin/python scrape_bulk.py
   ```

2. *(Optional local baseline on Apple Silicon / CPU, ~3 min after caching):*

   ```bash
   .venv/bin/python train_fast_scorer.py
   ```

3. Upload `yt_data_bulk.zip` (and optionally `results/sft_7b_swap_preds.json`) as a private Kaggle Dataset, open `notebooks/train_direct_7b.ipynb` on **Kaggle GPU T4 x2** (`Internet ON`), and run **Save Version → Save & Run All**. It trains `Qwen2.5-VL-7B` directly on single-token `[logit(A), logit(B)]` ratio-weighted BCE with label smoothing and validation-fitted temperature calibration.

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

### Post-training progression (local & Kaggle/Drive JSONs)

All models evaluated on the same frozen 50-pair `vault.jsonl`:

| Run | Source file | Accuracy | Brier | Invalid | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `ensemble_direct_sft_7b` | `results/ensemble_direct_sft_7b_preds.json` | **82.0%** | **0.1138** | 0 | 50/50 blend of Direct 7B + SFT 7B; lowest Brier overall |
| **`direct_7b`** | `results/direct_7b_preds.json` | **82.0%** | **0.1415** | 0 | **Best standalone model (41/50, $0 teacher)** — ties GPT-6 Luna on accuracy, beats **all** frontier models on Brier; 82.1% A / 81.8% B recall |
| `direct_7b_swap` | `results/direct_7b_swap_preds.json` | **80.0%** | **0.1425** | 0 | Standalone double-pass swap (40/50); ties Haiku 5.5, beats all frontier models on Brier |
| `ensemble_7b_siglip` | `results/ensemble_7b_siglip_preds.json` | 80.0% | 0.1911 | 0 | Fixed 70/30 blend of SFT 7B Swap + SigLIP (203M) |
| `sft_7b_swap` | `results/sft_7b_swap_preds.json` | 78.0% | 0.1960 | 0 | Best distilled-SFT run (39/50); beats Qwen3.8 Flash & SubQ Savant 1.4 Free |
| `sft_7b` | `results/sft_7b_preds.json` | 76.0% | 0.1817 | 0 | Beats Qwen3.8 Flash on accuracy & Brier; ties SubQ Savant 1.4 Free |
| `siglip_scorer` | `results/siglip_scorer_preds.json` | 70.0% | 0.1663 | 0 | Frozen 203M SigLIP + 6 KB antisymmetric linear head on M1 ($0, no LLM) |
| `sft_3b` | `results/sft_3b_preds.json` | 60.0% | 0.3037 | 0 | Balanced 28 A / 22 B picks on 137 pairs; overconfident Brier |
| `raw_7b` | `results/raw_7b_preds.json` | 58.0% | 0.3099 | 0 | Heavy **A-bias** — 45 A / 5 B picks (13.6% B recall) |
| `raw_direct_7b_swap` | `results/raw_direct_7b_swap_preds.json` | 54.0% | 0.2709 | 0 | Untrained Direct 7B baseline (+28.0% acc / -0.1294 Brier after training) |
| `grpo_3b` | `results/trained_3b_preds.json` | 52.0% | 0.3596 | 1 | **A-collapse** — 0/22 B recall (2 generations) |
| `raw_7b_swap` | `results/raw_7b_swap_preds.json` | 48.0% | 0.3105 | 0 | Position-debiased raw 7B baseline (28 A / 22 B picks) |
| `dpo_3b` | `results/dpo_3b_preds.json` | 46.0% | 0.2667 | 5 | **A-collapse** — 0/22 B recall; DPO ran on raw base with frozen vision |

Progression highlights:
- **3B v1 (137 pairs):** GRPO and raw-base DPO collapsed to A (0/22 B recall); distilled SFT fixed the balance (`60.0%`) but stayed overconfident.
- **7B Distilled SFT (610 pairs, cropped 16:9, A/B swap aug):** Jumped from `48.0%` unbiased raw 7B to `78.0%` swap-logit (`76.0%` / `0.1817` Brier single-pass), beating Qwen3.8 Flash and SubQ Savant 1.4 Free.
- **Teacher-free Direct 7B (2,047 age-matched pairs, $0 API cost):** Dropping JSON essays and optimizing ratio-weighted, label-smoothed pairwise BCE straight on real YouTube winners pushed standalone `Qwen2.5-VL-7B` from `54.0%` → **`82.0%` (`0.1415` Brier)** — tying GPT-6 Luna on accuracy and beating every frontier model on Brier calibration. Blending Direct 7B + SFT 7B drops Brier further to **`0.1138`**.

`results/README.md` lists the exact Drive/Kaggle paths and file names.

## Repo layout

```
.
├── scrape.py                  # Phase 1: 32-channel scraper + letterbox crop + frozen vault
├── scrape_bulk.py             # Phase 4: 97-channel age-matched bulk scraper + lean Kaggle zip
├── audit.py                   # Phase 1: stats + sample HTML
├── eval_blind.py              # Phase 2: blind frontier benchmark
├── build_eval_review.py       # Phase 2: 17-model interactive review HTML
├── distill_train.py           # Phase 3c: GPT-6 Luna teacher distillation + re-zip
├── train_fast_scorer.py       # Phase 4: M1/CPU frozen SigLIP antisymmetric scorer + head export
├── app.py                     # Gradio UI (free HF Spaces CPU SigLIP or GPU Direct 7B)
├── requirements_space.txt     # Minimal HF Spaces CPU dependencies for app.py
├── upload_hf.py               # 1-command Hugging Face Hub LoRA + Model Card uploader
├── docs/index.html            # Static GitHub Pages 17-model interactive benchmark viewer
├── docs/demo.html             # Client-side 203M SigLIP browser demo (70%, $0; not the 82% Direct 7B)
├── docs/siglip_head.json      # Exported 6.5 KB head (1537 weights + temperature) for the browser demo
├── models/siglip_head.npz     # 6.5 KB trained antisymmetric SigLIP linear scorer
├── notebooks/
│   ├── train_grpo.ipynb       # Phase 3a: GRPO (reference; not free-tier viable)
│   ├── train_dpo.ipynb        # Phase 3b: DPO (T4-safe)
│   ├── train_sft.ipynb        # Phase 3c: distilled SFT (7B/3B, swap aug + logit eval)
│   ├── train_dpo_onpolicy.ipynb  # Stage 2: Kaggle on-policy hard-negative DPO
│   ├── train_direct_7b.ipynb  # Phase 4: Kaggle teacher-free Direct 7B scorer (82% / 0.1415 Brier)
│   └── demo.ipynb             # 1-click Colab/Kaggle Gradio demo for the 82% Direct 7B model
├── results/                   # tracked *_preds.json for all local runs
├── data/                      # gitignored: jsonl, thumbs, caches, generated HTML/JSON
└── yt_data*.zip               # gitignored: Colab/Kaggle upload archives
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
