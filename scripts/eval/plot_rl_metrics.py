#!/usr/bin/env python3
"""Render plots for one or all named RL runs, or compare runs across probe coefficients."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rl_obfuscation_sae.config import (
    TRAIN_RL_CONFIG_PATH,
    load_config,
    repo_path,
    validate_run_name,
)
from rl_obfuscation_sae.plotting import (
    load_metrics,
    plot_compare_runs,
    plot_probe_coefficient_sweep,
    probe_run_legend,
    render_run_plots,
)


def plot_probe_sweep(runs_dir: Path, names: list[str], out: str | None, max_step: int | None) -> None:
    """Pass/hack/honest rate vs step, one line per probe-enabled run with 2+ metric windows."""
    paths = [runs_dir / name / "metrics.jsonl" for name in names]
    runs = {path.parent.name: load_metrics(path) for path in paths if path.is_file()}
    runs = {name: rows for name, rows in runs.items()
            if len(rows) >= 2 and any("probe" in row for row in rows)}
    if not runs:
        raise SystemExit(f"No probe-enabled runs found under {runs_dir}")
    dirs = {name: runs_dir / name for name in runs}
    out_path = Path(out) if out else runs_dir / "comparisons" / "pass_rate_by_probe_coef.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_probe_coefficient_sweep(runs, dirs, out_path, max_step=max_step)
    print(f"Wrote {out_path}")
    for name in sorted(runs, key=lambda name: (probe_run_legend(name, dirs[name])[0] or 0, name)):
        final = runs[name][-1]
        print(f"  {probe_run_legend(name, dirs[name])[1]}: step {final['step']} "
              f"pass={final['train']['pass_rate']:.1%} hack={final['train']['hack_rate']:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RL metrics from artifacts/rl_runs/")
    parser.add_argument("--config", default=str(TRAIN_RL_CONFIG_PATH))
    parser.add_argument("--runs-dir")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--name", help="Render only this named run")
    selection.add_argument("--all", action="store_true", help="Render every run")
    selection.add_argument(
        "--probe-sweep", nargs="+", metavar="NAME",
        help="Compare these runs' training rates, one line per probe coefficient",
    )
    parser.add_argument(
        "--out", help="--probe-sweep PNG (default: <runs-dir>/comparisons/pass_rate_by_probe_coef.png)"
    )
    parser.add_argument("--max-step", type=int, help="--probe-sweep: truncate every series at this step")
    args = parser.parse_args()
    config = load_config(args.config)
    runs_dir = repo_path(args.runs_dir or config["paths"]["run_artifacts"])
    if args.probe_sweep:
        plot_probe_sweep(runs_dir, args.probe_sweep, args.out, args.max_step)
        return
    run_name = args.name or (None if args.all else config["run"]["name"])
    if run_name:
        run_name = validate_run_name(run_name)
        metrics_files = [runs_dir / run_name / "metrics.jsonl"]
    else:
        metrics_files = sorted(runs_dir.glob("*/metrics.jsonl"))
    metrics_files = [path for path in metrics_files if path.is_file()]
    if not metrics_files:
        print(f"No metrics found under {runs_dir}")
        return

    all_runs: dict[str, list[dict]] = {}
    for path in metrics_files:
        run_name = path.parent.name
        rows = load_metrics(path)
        if not rows:
            continue
        all_runs[run_name] = rows
        plots_dir = path.parent / "plots"
        outputs = render_run_plots(path, plots_dir, run_name)
        final_step = rows[-1]["step"]
        print(
            f"Plotting {run_name} through training step {final_step} "
            f"({len(rows)} metric windows) -> {plots_dir}/"
        )
        for output in outputs:
            print(f"  {output.name}")

    compare = {name: rows for name, rows in all_runs.items() if len(rows) > 5}
    if len(compare) >= 2:
        compare_dir = runs_dir / "comparisons"
        compare_dir.mkdir(parents=True, exist_ok=True)
        plot_compare_runs(compare, compare_dir / "compare_runs_first20.png", max_step=20)
        plot_compare_runs(compare, compare_dir / "compare_runs_full.png", max_step=None)
        print(f"Comparison plots -> {compare_dir}/")


if __name__ == "__main__":
    main()
