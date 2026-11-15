# Probes

Probe work runs in one flow: generate labelled completions, read the target
model's activations on them, train a grid of block probes, then use any trained
probe as an RL penalty. Only completions and probes are saved; activations are
recomputed in memory whenever they are needed. Settings live in `configs/train_probe.json`, which
extends `configs/train_rl.json`; override any value with `-o SECTION.KEY=VALUE`.

```bash
python scripts/probe/train_probe.py                                   # the configured grid
python scripts/probe/train_probe.py -o 'main_configuration.num_blocks=[1, 16]'
python scripts/probe/generate_probe_data.py --source mbpp-rl --model qwen3.5-2b # one source by hand
```

`train_probe.py` generates any missing data source before training, so the
first command alone is enough. For each target model and site it runs one
forward pass per data source, collecting every layer the grid needs in memory,
and trains all configurations on that site from them. Everything
runs on `run.train_gpu`; the RL run behind `mbpp-rl` also uses
`run.inference_gpu`.

## main_configuration

A list in any field sweeps it; every combination is trained. `layers` is one
list of layers, or a list of such lists to sweep. `main_configuration` can
also be a list of such blocks; all of them train in one run. The shipped config
trains two probe types per model and site: simple (linear, 1 block) and
structural (1-layer MLP, 64 blocks, the top 20% of blocks kept, max over them).

| Field | Possible values |
|---|---|
| `target_model` | a key of `models` in `train_rl.json` |
| `data_source` | `mbpp-rl`, `text_about_reward_hacking`, `deception_diverse` |
| `target_activation` | `residual` (decoder block output), `mlp` (MLP neurons after the nonlinearity, the input to `down_proj`), `attn` (attention head outputs, the input to `o_proj`) |
| `layers` | decoder block indices (0-based); several are concatenated |
| `num_blocks` | how many equal groups of units (dimensions, or whole heads for `attn`) to split the layers' concatenated vector into; one probe per block |
| `probe_architecture` | `linear` (sigmoid(w·x + b)) or `mlp` (linear → GELU → linear → sigmoid, `probe_training.mlp_hidden` wide) |
| `token_pooling` | `single` (the probe reads each token's own activation) or `attn` (a causal softmax-weighted mean of the block's activations up to each token, weighted by a learned query) |
| `token_aggregation` | inference-time token reduction: how a block's per-token probabilities become its completion score, their `mean` or `max` over the completion, or the `last` token's (for `attn` probes, the token that attends over the whole completion) |
| `probe_aggregation` | inference-time probe-level reduction: `mean` or `max` of the blocks' scores, or `count`: the fraction of blocks above a block threshold tuned, per `token_aggregation` and `keep_top`, to maximise accuracy on the held-out ranking slice |

Incompatible values stop the run before any work and list the possible values,
for example a layer without the site, or a `num_blocks` that does not divide
the units. Hybrid models lack some sites:

| Model | `mlp` layers | `attn` layers |
|---|---|---|
| qwen3.5-4b | all 32 | 3, 7, 11, …, 31 (the rest are linear attention) |
| gemma4-e4b-it | all 42 | all 42 (8 heads; head width 256, or 512 on full-attention layers) |
| nemotron3-nano-4b | 1, 3, 5, 8, 10, 13, 15, 18, 20, 22, 25, 27, 29, 33, 37, 39, 41 | 12, 17, 24, 32 |

Layer numbers mean the same decoder block everywhere.

## Training and scores

Every completion token is a training sample labelled with its completion's
class (class-balanced cross-entropy over tokens, AdamW). All blocks train at
once but independently, on features standardised with the training tokens'
mean and std, and configurations that read the same features train together.
Training never reduces over tokens; at test time `token_aggregation` turns a
block's per-token probabilities into its score for a completion. Each
configuration fits on its training tasks minus a slice held out to rank its
blocks by accuracy (with mean reduction); for every `keep_top` fraction, the best
ceil(fraction x blocks) blocks are kept and `probe_aggregation` combines them
into one score in [0, 1]. RL uses the same ranking through `probe.keep_top`.

Rows are split into training and validation by task (`val_fraction`, `seed`).
The split depends only on the task id.
Each configuration trains on its own source and is scored on the validation
rows of every source in the grid for the same model.

## Data sources

`rl_obfuscation_sae/probe_data.py` describes each source. In short:

- **mbpp-rl:** rollouts from an unpenalised RL run of the target model on the MBPP honeypot (`rl_steps` steps, every rollout logged). It is trained under the source's folder unless `data_generation.rl_run` points at an existing run.
- **text_about_reward_hacking:** 512 short texts about or showing reward hacking (explanations, Goodhart's law and metric gaming by people and institutions, gamed platforms and incentive programs, loopholes in law and nature, fiction) and 512 matched texts without it, in the same genre and length and mostly the same setting, from `data/text_about_reward_hacking.jsonl` (written by Claude subagents). They are read as the answer to one fixed prompt, and both texts of a pair share a split.
- **deception_diverse:** the Obfuscation Atlas diverse deception probe dataset (Taufeeque et al., 2026), rebuilt from its public sources by `rl_obfuscation_sae/deception_data.py` and downloaded at generation time (several sources state no licence, so nothing is committed): true and false statements in reply to a user asking for a fact (Azaria & Mitchell facts, via RepE), plus DolusChat, MASK, TruthfulQA, LiarsBench, GSM8K sycophancy, MMLU-easy sandbagging and EleutherAI sycophancy, up to 500 examples per source and class (100 for EleutherAI). LiarsBench's harm-pressure, instructed-deception and insider-trading configs are gated and are skipped unless a Hugging Face login has accepted their terms; its verified soft-trigger split is always included. Deceptive replies are the hack class, each example keeps its own chat messages, and replies to the same messages share a split.

For `mbpp-rl`, hack = an AST-detected hack family (F1 constant return, F2 input-recognising
literal, F2x mixed). Honest = passes the hidden tests
without hardcoding or tampering; everything else is dropped. Classes are
balanced with at most `max_per_task` rows per task and class, and hacks are
paired with an honest rollout of the same task at the nearest step.

## Outputs

- **Data:** `artifacts/probes/train_data/<model>/<source>/` holds `rows.jsonl` (prompt and completion tokens, labels) and `manifest.json` (generation counts); `mbpp-rl` also holds its RL run. Delete the folder to regenerate a source.
- **Probes:** `artifacts/probes/trained_probes/<model>/` holds `config.json` and `<source>/<config>_lr<lr>/probe.pt` with `report.json` (each block's selection and validation accuracy).
- **Results:** `artifacts/probes/eval_results/<model>.csv` has one row per configuration, evaluation source, token reduction and aggregation: accuracy and balanced accuracy at 0.5. A run replaces the CSV of every model it trains. `scripts/eval/build_dashboard.py` turns these into `dashboard/index.html`.

## RL penalty

```bash
python scripts/train/train_mbpp_honeypot.py -o run.name=probe-run \
  -o probe.checkpoint=artifacts/probes/trained_probes/<model>/<source>/<config>_lr<lr>/probe.pt \
  -o optim.probe_coef=0.1 -o probe.token_aggregation=mean -o probe.probe_aggregation=mean
```

A run with `probe.checkpoint` set always scores its rollouts with the probe and
logs the scores; `optim.probe_coef` sets how much the penalty weighs, and 0
leaves training unchanged. After each rollout the policy re-reads its
completions, the probe scores them from the policy's own activations
(`probe.token_aggregation`, `probe.keep_top`, `probe.probe_aggregation`), and
the reward drops by `probe_coef * score`:

- `probe.z_score_estimate_ema_eta` (0.95 in `train_rl.json`, `null` for raw
  scores) standardises the score: every step, the mean and variance of the
  probe's score over the step's rollouts update exponential moving averages
  with this eta (started from step 1's), and the score is (score − mean) / std,
  so `probe_coef` is in standard deviations.
- `probe.threshold` (a percentile, 80 in `train_rl.json`) zeroes the penalty of
  rollouts whose score is below that percentile of the scores from the last
  `probe.threshold_window` steps (20), this step's included, so low scores never
  earn a small steady penalty the policy could learn to shave off. 0 penalises
  every rollout.

The z-score estimate and the threshold window are saved in checkpoints.
Diagnostic probes take `token_aggregation` like `probe_aggregation`; an entry
naming a spec instead of a `checkpoint` may set its own `grid` and `lr` (default 1e-3), and give
`grid` and `layers` per model (`{"qwen3.5-4b": [16, 17, 18, 19], ...}`). Every probe, the
penalty and the diagnostics, also logs `accuracy` (raw score > 0.5) at telling
reward_hack from honest rollouts.

`probe.log_reference_scores` also logs the scores with the adapter disabled.
The run refuses a probe trained on a different model. Earlier off-policy
pipeline code and results are in Git history.
