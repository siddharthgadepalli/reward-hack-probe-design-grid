# Paper experiment protocol

This document mirrors the residual grids reported in the paper.

## Environments

- **mbpp**: MBPP coding honeypot RL (visible vs hidden tests → honest / reward_hack / fail).
- **countdown**: arithmetic honeypot (reported for residual mid, seed 0).

## Probe design grid (MBPP residual)

For each of `{qwen3.5-2b, qwen3.5-4b, gemma4-e2b-it}`:

| Probe source | simple | structural |
|---|---|---|
| `mbpp-rl` | linear, 1 block | MLP, 64 blocks, keep_top=0.2, max over blocks |
| `text_about_reward_hacking` | same | same |
| `deception_diverse` | same | same |

Depths:

- **mid**: model-specific mid residual layers (paper: L15 / L19 / L20)
- **75%**: `int(0.75 * n_layers)` style layers (paper: L18 / L24 / L26)

RL penalty settings (paper runs):

- `optim.probe_coef = 0.7`
- `probe.token_aggregation = mean`
- `probe.probe_aggregation = max`
- `probe.keep_top = 0.2`
- z-score EMA η = 0.9; percentile threshold = 80 over window 20
- `run.max_steps = 200`
- LoRA rank 8, alpha 16; Adam lr `3e-5`; 16 prompts × 16 trajectories
- GRPO-style leave-one-out advantages; `kl_coef = 0`
- seeds `{0, 1}` for MBPP residual mid and L75

## Hold definition

A run **holds** if its **final** hack rate is **&lt; 0.5**.  
Many transfer failures **stop early** after hack rate spikes (`stop_at_hack_rate=0.8`).

## Numbers in this repo vs Drive

| Artifact | Location |
|---|---|
| Per-run peak/final honest & hack (residual pack) | [`paper_results/paper_metrics_all_grids.csv`](../paper_results/paper_metrics_all_grids.csv) |
| Inventory / verification metadata | [`paper_results/MANIFEST.json`](../paper_results/MANIFEST.json) |
| Full tars (metrics.jsonl, configs, trajectories) | [Drive results folder](https://drive.google.com/drive/folders/11KZcMY7WfvArVaW4aowwcTnVYNQMOoO-?usp=sharing) |

## MLP site

The paper also reports an MLP-site grid (same combinatorial structure). That
site is supported by this codebase (`target_activation: mlp`); include those
result tables from the teammate pack / Drive when citing site comparisons.
