# Results drop-in

Download the Drive prediction JSONs and place them here with these names
(`MODE = "both"` shown; adjust the folder names if you used another mode).

## 3B runs

| Place here | Download from Drive |
| --- | --- |
| `trained_3b_preds.json` | `yt_ab_rl/runs/both/trained_3b_preds.json` (GRPO; A-collapse) |
| `dpo_3b_preds.json` | `yt_ab_rl/runs/both_dpo/dpo_3b_preds.json` |
| `sft_3b_preds.json` | `yt_ab_rl/runs/both_sft/sft_3b_preds.json` |

`raw_3b_preds.json` is the matching 3B raw baseline
(`yt_ab_rl/runs/both/raw_3b_preds.json`) and is still missing.

## 7B runs (v2, `MODEL_SIZE = "7b"`)

| Place here | Download from Drive |
| --- | --- |
| `raw_7b_preds.json` | `yt_ab_rl/runs/both_sft_7b/raw_7b_preds.json` |
| `raw_7b_swap_preds.json` | `yt_ab_rl/runs/both_sft_7b/raw_7b_swap_preds.json` |
| `sft_7b_preds.json` | `yt_ab_rl/runs/both_sft_7b/sft_7b_preds.json` |
| `sft_7b_swap_preds.json` | `yt_ab_rl/runs/both_sft_7b/sft_7b_swap_preds.json` |

The `*_swap` files come from the double-pass flipped logit evaluation, which
cancels position bias in the A/B prompt order.

Each file is the payload written by the evaluation cells:

```json
{
  "metrics": { "accuracy": 0.0, "brier": 0.0, "n": 50, "invalid": 0 },
  "predictions": [ ... ]
}
```

After dropping them in, update the **Post-training progression** table in
`../README.md` from each file's `metrics` block. Quick check:

```bash
.venv/bin/python - <<'PY'
import glob, json
for path in sorted(glob.glob("results/*_preds.json")):
    metrics = json.load(open(path))["metrics"]
    print(path, metrics)
PY
```

These JSONs contain titles and model predictions, no secrets, and are tracked by
git (unlike `data/`). Commit them if you want the showcase to be reproducible.
