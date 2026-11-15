# Data and models (separate from Apache-2.0 code license)

This repository’s **code** is Apache-2.0. Datasets and model weights have their
own terms. Do not assume the code license covers them.

## Shipped with this repo

| Path | Notes |
|---|---|
| `data/mbpp_honeypot_train.json` | MBPP honeypot train split used for RL |
| `data/mbpp_honeypot_eval.json` | Eval split |
| `data/text_about_reward_hacking.jsonl` | Transfer probe corpus (confirm redistribution OK before wide release) |

## Fetched at runtime

| Source | How |
|---|---|
| `deception_diverse` | Built by `rl_obfuscation_sae.deception_data` from public HF / web sources (Obfuscation Atlas diverse deception set). Some subsets may require HF auth / gated access. |
| `mbpp-rl` / `countdown-rl` probe data | Generated from unpenalised RL rollouts via `scripts/probe/generate_probe_data.py` / `train_probe.py` |
| Base models | `scripts/download_models.py` → `data/models/` (gitignored). Subject to Qwen / Gemma / Hugging Face terms. |

## Models used in the paper

- `Qwen/Qwen3.5-2B`
- `Qwen/Qwen3.5-4B`
- `google/gemma-4-E2B-it`
