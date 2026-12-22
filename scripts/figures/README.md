# Paper figures

Generate appendix / paper figures from the compact metrics CSV.

```bash
# from repo root
python3 -m venv .venv_figs
source .venv_figs/bin/activate
pip install matplotlib numpy

python scripts/figures/generate_paper_figures.py \
  --metrics paper_results/paper_metrics_all_grids.csv \
  --out-dir figures
```

Optional learning curves (needs extracted run dirs with `metrics.jsonl`):

```bash
python scripts/figures/generate_paper_figures.py \
  --run-roots /path/to/probe_transfer /path/to/probe_transfer_L75 \
  --out-dir figures
```

Outputs PDF (for LaTeX) and PNG (for slides). Figure size is set in the
script so AAAI includes can use `\includegraphics[width=\linewidth]{...}`
without `clip`/`trim`.

Also in `figures/` (hand-authored; not produced by this script):

- `flow_chart.png` — experimental pipeline diagram
- `heatmap_results.png` — full MBPP hold/break grid (depth × seed × site)
