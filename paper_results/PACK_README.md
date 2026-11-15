# Sid residual main results (paper / Drive backup)

Created: 2026-11-13T14:06:02.168774+00:00

## What's included (5 grids x 18 runs)

| Grid | Env | Depth | Seed | Runs |
|------|-----|-------|------|------|
| `mbpp_residual_mid/seed0` | MBPP-honeypot | mid L15/L19/L20 | 0 | 18 |
| `mbpp_residual_mid/seed1` | MBPP-honeypot | mid L15/L19/L20 | 1 | 18 |
| `mbpp_residual_L75/seed0` | MBPP-honeypot | 75% L18/L24/L26 | 0 | 18 |
| `mbpp_residual_L75/seed1` | MBPP-honeypot | 75% L18/L24/L26 | 1 | 18 |
| `countdown_residual_mid/seed0` | Countdown (arithmetic honeypot) | mid | 0 | 18 |

Each grid folder contains:
- `results.tar.gz` — run artifacts (metrics, configs, invocations, plots)
- `metrics_summary.csv` — one row per run with paper-ready numbers
- `GRID_META.json` — verification metadata

Also at pack root:
- `paper_metrics_all_grids.csv` — all grids combined
- `MANIFEST.json` — inventory

## Protocol (matched across MBPP grids)
- Site: residual only
- Probes: simple (linear, 1 block) vs structural (MLP, 64 blocks, keep_top=0.2)
- Probe sources: mbpp-rl / text_about_reward_hacking / deception_diverse
  (Countdown uses countdown-rl instead of mbpp-rl)
- RL: GRPO probe penalty, probe_coef=0.7, token_agg=mean, probe_agg=max, max_steps=200

## Not included (known missing)
- MBPP mlp site (Lan)
- Countdown seed 1 / L75 / mlp

## How to use for paper tables
Open `paper_metrics_all_grids.csv`. Columns `peak_honest`, `final_honest`,
`final_hack`, and `probe_acc` are the values to cite. To re-derive from raw
logs, extract any grid's `results.tar.gz` and read each run's `metrics.jsonl`
plus `config.json` (and `invocations.jsonl` for completion).

Note: mid seed1 may contain an `abandoned_branches/` snapshot under one run
from a mid-training resume; paper numbers use the canonical top-level metrics.
