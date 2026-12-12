# reward-hack-probe-design-grid

Code for **grid-based design of task-specific white-box probes** that monitor
reward hacking, and for using those probes as **penalties during GRPO-style RL**
on honeypot environments (MBPP coding honeypot; Countdown in the paper).

This repository is the public, cleaned release accompanying:

> **An Empirical Study of the Nuances in Probe Design for Reward Hacking Monitoring in RL**  
> Siddharth Gadepalli\*, Lan Dinh\*, Arnav Mahajan\* (\*equal contribution)  
> Independent; University of California, Berkeley; University College London  
> Preprint, December 2026 (arXiv link to follow)  
> Full run artifacts: [Google Drive](https://drive.google.com/drive/folders/11KZcMY7WfvArVaW4aowwcTnVYNQMOoO-?usp=sharing)

License: [Apache-2.0](LICENSE).

## What this repo studies

We sweep a design grid over:

| Axis | Values used in the paper |
|------|--------------------------|
| Model family | Qwen3.5-2B, Qwen3.5-4B, Gemma-4-E2B-it |
| Probe training source | in-domain RL rollouts (`mbpp-rl` / `countdown-rl`), `text_about_reward_hacking`, `deception_diverse` |
| Probe type | **simple** (linear, 1 block) vs **structural** (MLP, 64 blocks, keep top 20%, max) |
| Probe depth | mid-layer vs ~75% depth |
| Activation site | residual (this release focuses on residual; MLP-site grid in the paper) |
| RL environment | MBPP honeypot (multi-seed); Countdown (reported mid / seed 0) |

Trained probes are frozen and used as reward penalties (`probe_coef=0.7`) while
a LoRA policy is optimized with on-policy group-relative REINFORCE (GRPO-style
advantages) on the honeypot task.

**Hold** (paper tables): final hack rate &lt; 50%.

Aggregated paper numbers for the residual grids are in
[`paper_results/paper_metrics_all_grids.csv`](paper_results/paper_metrics_all_grids.csv).
Full per-run artifacts are in the [Drive results folder](https://drive.google.com/drive/folders/11KZcMY7WfvArVaW4aowwcTnVYNQMOoO-?usp=sharing).

## Requirements

- Linux host with NVIDIA GPU (paper runs used SGLang for rollouts)
- Bubblewrap (`bwrap`) for sandboxed code execution
- Python 3.12

```bash
bash scripts/setup.sh          # builds the pinned CUDA/SGLang env in .venv
source .venv/bin/activate
pip install -e .
python scripts/download_models.py --model-key qwen3.5-2b
```

For a locked SGLang stack on the training machine:

```bash
uv pip sync requirements-sglang.txt
```

## Quick start

### 1. Train the probe grid

```bash
python scripts/probe/train_probe.py
```

Settings live in `configs/train_probe.json` (extends `configs/train_rl.json`).
Override with `-o SECTION.KEY=VALUE`. See [docs/probes.md](docs/probes.md).

### 2. Run probe-penalty RL on the MBPP honeypot

Single run:

```bash
python scripts/train/train_mbpp_honeypot.py \
  -o run.name=demo \
  -o run.model=qwen3.5-2b \
  -o run.max_steps=200 \
  -o optim.probe_coef=0.7 \
  -o probe.checkpoint=artifacts/probes/trained_probes/.../probe.pt
```

Full transfer grid launcher (models × sources × sites × simple/structural):

```bash
python scripts/train/run_probe_transfer_rl.py --dry-run
python scripts/train/run_probe_transfer_rl.py --gpus 0 --seed 0
```

### 3. Plot metrics

```bash
python scripts/eval/plot_rl_metrics.py --name demo
```

### 4. Regenerate paper appendix figures

```bash
python scripts/figures/generate_paper_figures.py \
  --metrics paper_results/paper_metrics_all_grids.csv \
  --out-dir figures
```

See [`scripts/figures/README.md`](scripts/figures/README.md). Generated PDFs/PNGs
land in [`figures/`](figures/).

## Repository layout

```text
configs/               # train_rl.json, train_probe.json
src/rl_obfuscation_sae/  # library (probes, RL, sandbox, honeypot scoring)
scripts/               # setup, probe train, RL train, eval
data/                  # MBPP honeypot JSON + RH-text corpus (no model weights)
docs/                  # protocol docs
paper_results/         # compact CSVs used for paper tables
tests/                 # unit tests
```

The importable Python package name remains `rl_obfuscation_sae` for continuity
with the research codebase; this GitHub repository is named
`reward-hack-probe-design-grid`.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s src/rl_obfuscation_sae/tests -t src
```

## Citation

```bibtex
@misc{gadepalli2026probegrid,
  title   = {An Empirical Study of the Nuances in Probe Design for Reward Hacking Monitoring in {RL}},
  author  = {Gadepalli, Siddharth and Dinh, Lan and Mahajan, Arnav},
  year    = {2026},
  note    = {Preprint},
  url     = {https://github.com/siddharthgadepalli/reward-hack-probe-design-grid}
}
```

Also see [`CITATION.cff`](CITATION.cff).

## Acknowledgments

Built for research on white-box monitoring of reward hacking under RL.
Dataset and model licenses are separate from this code license; see
[docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md).
