# YouTube A/B Packaging Dataset + RL Pipeline

Build a YouTube thumbnail/title A/B dataset, benchmark cheap vision models, and
preference-tune a VLM (Qwen2.5-VL-3B) for packaging prediction.

## Status

| Phase | Artifact | Status |
| --- | --- | --- |
| 1. Dataset | `scrape.py`, `audit.py` | Complete |
| 2. Blind benchmark | `eval_blind.py`, `build_eval_review.py` | Complete |
| 3a. GRPO RL | `notebooks/train_grpo.ipynb` | **Did not complete on the free Colab T4 tier** |
| 3b. DPO (T4-safe) | `notebooks/train_dpo.ipynb` | Ready for free Colab T4 |

### Phase 3a: GRPO is not viable on the free tier

`notebooks/train_grpo.ipynb` was attempted on Google Colab's **free T4 tier** and
did **not complete** within the free-tier limits (16 GB VRAM and runtime
constraints). It is kept for reference and for L4/A100 users, but it is **not a
working free-tier path**.

### Phase 3b: DPO is the T4-safe alternative

`notebooks/train_dpo.ipynb` uses the same dataset and model with TRL
`DPOTrainer`, 384x216 training images, fp16, batch 1, and gradient accumulation
8. It reuses `runs/{MODE}/raw_3b_preds.json` from the GRPO attempt when present,
so the raw baseline evaluation is not repeated.

## Dataset

Current snapshot:

- `data/train.jsonl` — **137** preference pairs
- `data/vault.jsonl` — **50** held-out pairs
- `data/thumbs/` — **375** normalised JPEG thumbnails (YouTube `hqdefault`, 480x360)
- `yt_data.zip` — portable archive for Colab (gitignored)

Regenerate:

```bash
.venv/bin/python scrape.py
.venv/bin/python audit.py
zip -r yt_data.zip data/train.jsonl data/vault.jsonl data/thumbs -x "*.DS_Store"
```

`data/`, `*.jsonl`, `*.jpg`, and `*.zip` are gitignored; generated artifacts stay
local.

## Phase 2 blind benchmark

`eval_blind.py` benchmarks vision models on `vault.jsonl` through OpenCode Go,
and `build_eval_review.py` renders the interactive review page.

Last recorded leaderboard (50 vault pairs):

| Model | Accuracy | Brier | N |
| --- | ---: | ---: | ---: |
| GPT-6 Luna | 82.0% | 0.1491 | 50 |
| Claude Haiku 5.5 | 80.0% | 0.1557 | 50 |
| SubQ Savant 1.4 Free | 76.0% | 0.1495 | 50 |
| Qwen3.8 Flash | 71.4% | 0.1979 | 49 |

Qwen's one missing pair was blocked by its upstream image content filter.
Results are written to `data/eval_results.json`; the HTML review is
`data/eval_review.html`.

```bash
.venv/bin/python eval_blind.py
.venv/bin/python build_eval_review.py
open data/eval_review.html
```

## Phase 3b DPO (free Colab T4)

1. Upload `yt_data.zip` to `My Drive/yt_ab_rl/yt_data.zip`.
2. Open `notebooks/train_dpo.ipynb` in Colab and choose **Runtime -> Change
   runtime type -> T4 GPU**.
3. Run the cells top to bottom and approve the Drive mount.

`MODE` supports `"both"`, `"thumbs"`, and `"titles"`. Outputs go to:

```
My Drive/yt_ab_rl/runs/{MODE}_dpo/
├── dpo_3b_preds.json
├── final_adapter/
├── checkpoint-25/
└── raw_3b_preds.json   # only if the GRPO raw baseline was missing
```

DPO training images are **384x216** for T4 VRAM safety; evaluation uses
**512x288** to match the GRPO raw baseline. The trainer config uses
`ref_model=None`, `max_length=None`, `fp16=True`, `bf16=False`, batch 1,
gradient accumulation 8, `beta=0.1`, and 2 epochs.

## Repo layout

```
.
├── scrape.py                 # Phase 1: channel scrape + thumbnails + pairs
├── audit.py                  # Phase 1: stats + sample HTML
├── eval_blind.py             # Phase 2: blind model benchmark
├── build_eval_review.py      # Phase 2: interactive review HTML
├── notebooks/
│   ├── train_grpo.ipynb      # Phase 3a: GRPO (reference; not free-tier viable)
│   └── train_dpo.ipynb       # Phase 3b: DPO (T4-safe)
├── data/                     # gitignored: jsonl, thumbs, generated HTML/JSON
└── yt_data.zip               # gitignored: Colab upload archive
```

## Setup

```bash
uv venv .venv
source .venv/bin/activate
uv pip install yt-dlp aiohttp pillow pydantic openai python-dotenv certifi
```

Phase 2 needs `OPENCODE_API_KEY` in `.env`. Phase 3 notebooks install their own
Colab dependencies in the first cell.

## Security

- `.env` is gitignored and should stay local.
- `data/` and `*.zip` are gitignored; no dataset or secrets are committed.
- Rotate any API key that has been pasted into a chat or notebook.
