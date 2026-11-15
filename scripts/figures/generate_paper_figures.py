#!/usr/bin/env python3
"""Generate publication figures for the probe-design-grid paper.

Reads the compact metrics CSV shipped in ``paper_results/`` and, optionally,
raw ``metrics.jsonl`` run logs for learning-curve panels.

Usage (from repo root)::

    python scripts/figures/generate_paper_figures.py
    python scripts/figures/generate_paper_figures.py \\
        --metrics paper_results/paper_metrics_all_grids.csv \\
        --run-roots /path/to/extracted/runs \\
        --out-dir figures

Outputs PDF + PNG (PDF for LaTeX; PNG for slides/README).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Academic-friendly defaults (Times-compatible, print-safe, no decorative glow).
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)

HOLD_THRESHOLD = 0.5
SOURCE_ORDER = ["mbpp_rl", "rh_text", "deception_div", "cd_rl"]
SOURCE_LABEL = {
    "mbpp_rl": "mbpp-rl",
    "rh_text": "RH-text",
    "deception_div": "deception",
    "cd_rl": "countdown-rl",
}
MODEL_ORDER = ["qwen3.5-2b", "qwen3.5-4b", "gemma4-e2b-it"]
MODEL_LABEL = {
    "qwen3.5-2b": "Qwen-2B",
    "qwen3.5-4b": "Qwen-4B",
    "gemma4-e2b-it": "Gemma",
}


def parse_run(row: dict) -> dict:
    name = row["run_name"]
    if name.startswith("cd__"):
        parts = name.split("__")
        model, source, ptype = parts[1], parts[2], parts[4]
        env = "countdown"
    else:
        parts = name.split("__")
        model, source, ptype = parts[0], parts[1], parts[3]
        env = "mbpp"
    depth = "mid" if "mid" in row["grid"] else ("L75" if "L75" in row["grid"] else "mid")
    return {
        **row,
        "env": env,
        "model": model,
        "source": source,
        "ptype": ptype,
        "depth": depth,
        "seed": str(row["seed"]),
        "final_hack": float(row["final_hack"]),
        "final_honest": float(row["final_honest"]),
        "peak_honest": float(row["peak_honest"]),
        "steps": int(row["steps"]),
        "hold": float(row["final_hack"]) < HOLD_THRESHOLD,
    }


def load_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return [parse_run(row) for row in csv.DictReader(handle)]


def hold_rate(rows: list[dict]) -> tuple[int, int]:
    return sum(1 for r in rows if r["hold"]), len(rows)


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)
    print(f"wrote {stem}.pdf/.png")


def fig_pipeline(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.2, 1.1, 1.7, 1.0, "Honeypot\nenvironment"),
        (2.2, 1.1, 1.7, 1.0, "Unpenalized\nRL rollouts"),
        (4.2, 1.1, 1.7, 1.0, "Train probe\n(source grid)"),
        (6.2, 1.1, 1.7, 1.0, "Frozen probe\npenalty in GRPO"),
        (8.2, 1.1, 1.7, 1.0, "Hold / break\n(hack < 50%)"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=0.9,
                edgecolor="black",
                facecolor="#f2f2f2",
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + boxes[i][2]
        x1 = boxes[i + 1][0]
        y = boxes[i][1] + boxes[i][3] / 2
        ax.add_patch(
            FancyArrowPatch(
                (x0 + 0.05, y),
                (x1 - 0.05, y),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=0.9,
                color="black",
            )
        )

    ax.text(
        5.0,
        0.35,
        "Probe sources: in-domain RL rollouts  |  RH-text  |  deception-diverse",
        ha="center",
        va="center",
        fontsize=8,
    )
    ax.set_title("Experimental pipeline", pad=6)
    save(fig, out_dir, "fig_pipeline")


def fig_hold_by_source(rows: list[dict], out_dir: Path) -> None:
    mbpp = [r for r in rows if r["env"] == "mbpp"]
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    sources = ["mbpp_rl", "rh_text", "deception_div"]
    x = np.arange(len(sources))
    width = 0.36
    mid_vals, l75_vals = [], []
    for src in sources:
        m = [r for r in mbpp if r["source"] == src and r["depth"] == "mid"]
        l = [r for r in mbpp if r["source"] == src and r["depth"] == "L75"]
        mid_vals.append(hold_rate(m)[0] / max(1, len(m)))
        l75_vals.append(hold_rate(l)[0] / max(1, len(l)))

    ax.bar(x - width / 2, mid_vals, width, label="Mid depth", color="#4d4d4d")
    ax.bar(x + width / 2, l75_vals, width, label="75% depth", color="#b3b3b3")
    ax.set_xticks(x)
    ax.set_xticklabels([SOURCE_LABEL[s] for s in sources])
    ax.set_ylabel("Hold rate")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.axhline(0.5, color="0.6", linewidth=0.6, linestyle="--")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("MBPP hold rate by probe source and depth")
    for i, (a, b) in enumerate(zip(mid_vals, l75_vals)):
        ax.text(i - width / 2, a + 0.03, f"{a:.0%}", ha="center", fontsize=7)
        ax.text(i + width / 2, b + 0.03, f"{b:.0%}", ha="center", fontsize=7)
    save(fig, out_dir, "fig_hold_by_source")


def fig_hold_heatmap(rows: list[dict], out_dir: Path) -> None:
    mbpp = [r for r in rows if r["env"] == "mbpp"]
    sources = ["mbpp_rl", "rh_text", "deception_div"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, depth, title in zip(axes, ["mid", "L75"], ["Mid depth", "75% depth"]):
        mat = np.zeros((len(MODEL_ORDER), len(sources)))
        annot = np.empty_like(mat, dtype=object)
        for i, model in enumerate(MODEL_ORDER):
            for j, src in enumerate(sources):
                subset = [
                    r
                    for r in mbpp
                    if r["model"] == model and r["source"] == src and r["depth"] == depth
                ]
                h, n = hold_rate(subset)
                mat[i, j] = h / max(1, n)
                annot[i, j] = f"{h}/{n}"
        im = ax.imshow(mat, cmap="Greys", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks(range(len(sources)))
        ax.set_xticklabels([SOURCE_LABEL[s] for s in sources], rotation=20, ha="right")
        ax.set_yticks(range(len(MODEL_ORDER)))
        ax.set_yticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                color = "white" if mat[i, j] > 0.55 else "black"
                ax.text(j, i, annot[i, j], ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.046, pad=0.04, label="Hold rate")
    fig.suptitle("MBPP holds by model × probe source", y=1.02, fontsize=10)
    save(fig, out_dir, "fig_hold_heatmap")


def fig_placement_flips(rows: list[dict], out_dir: Path) -> None:
    mbpp = [r for r in rows if r["env"] == "mbpp"]
    by_key: dict[tuple, dict] = {}
    for r in mbpp:
        key = (r["seed"], r["model"], r["source"], r["ptype"])
        by_key.setdefault(key, {})[r["depth"]] = r

    both_hold = both_break = mid_only = l75_only = 0
    for key, d in by_key.items():
        if "mid" not in d or "L75" not in d:
            continue
        mh, lh = d["mid"]["hold"], d["L75"]["hold"]
        if mh and lh:
            both_hold += 1
        elif (not mh) and (not lh):
            both_break += 1
        elif mh:
            mid_only += 1
        else:
            l75_only += 1

    labels = ["Both hold", "Both break", "Mid only", "75% only"]
    vals = [both_hold, both_break, mid_only, l75_only]
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    bars = ax.bar(labels, vals, color=["#2c2c2c", "#8c8c8c", "#5a5a5a", "#bdbdbd"])
    ax.set_ylabel("Paired cells (n=36)")
    ax.set_title("Mid vs 75%: paired hold outcomes")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, str(v), ha="center", fontsize=8)
    ax.set_ylim(0, max(vals) + 3)
    save(fig, out_dir, "fig_placement_flips")


def fig_simple_vs_structural(rows: list[dict], out_dir: Path) -> None:
    mbpp = [r for r in rows if r["env"] == "mbpp"]
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    depths = ["mid", "L75"]
    x = np.arange(len(depths))
    width = 0.36
    simple, structural = [], []
    for depth in depths:
        s = [r for r in mbpp if r["depth"] == depth and r["ptype"] == "simple"]
        t = [r for r in mbpp if r["depth"] == depth and r["ptype"] == "structural"]
        simple.append(hold_rate(s)[0] / max(1, len(s)))
        structural.append(hold_rate(t)[0] / max(1, len(t)))
    ax.bar(x - width / 2, simple, width, label="Simple", color="#4d4d4d")
    ax.bar(x + width / 2, structural, width, label="Structural", color="#b3b3b3")
    ax.set_xticks(x)
    ax.set_xticklabels(["Mid", "75%"])
    ax.set_ylabel("Hold rate")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Simple vs structural probes (MBPP)")
    save(fig, out_dir, "fig_simple_vs_structural")


def fig_env_compare(rows: list[dict], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    groups = [
        ("MBPP\nin-domain", [r for r in rows if r["env"] == "mbpp" and r["source"] == "mbpp_rl"]),
        ("MBPP\ntransfer", [r for r in rows if r["env"] == "mbpp" and r["source"] != "mbpp_rl"]),
        ("Countdown\nin-domain", [r for r in rows if r["env"] == "countdown" and r["source"] == "cd_rl"]),
        ("Countdown\ntransfer", [r for r in rows if r["env"] == "countdown" and r["source"] != "cd_rl"]),
    ]
    rates = []
    labels = []
    counts = []
    for label, subset in groups:
        h, n = hold_rate(subset)
        rates.append(h / max(1, n))
        labels.append(label)
        counts.append(f"{h}/{n}")
    ax.bar(range(len(rates)), rates, color="#595959")
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Hold rate")
    ax.set_ylim(0, 1.08)
    ax.set_title("Hold rates by environment and domain match")
    for i, (rate, count) in enumerate(zip(rates, counts)):
        ax.text(i, rate + 0.03, count, ha="center", fontsize=8)
    save(fig, out_dir, "fig_env_compare")


def _load_curve(metrics_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps, honest, hack = [], [], []
    for line in metrics_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        train = row.get("train") or {}
        steps.append(int(row["step"]))
        honest.append(float(train.get("honest_rate", float("nan"))))
        hack.append(float(train.get("hack_rate", float("nan"))))
    return np.asarray(steps), np.asarray(honest), np.asarray(hack)


def fig_learning_curves(run_roots: list[Path], out_dir: Path) -> None:
    """Plot a few representative MBPP mid seed0 curves if logs are available."""
    # Prefer mid seed0 extracted runs.
    candidates = [
        ("Qwen-2B / mbpp-rl / simple", "qwen3.5-2b__mbpp_rl__residual__simple"),
        ("Qwen-2B / RH-text / simple", "qwen3.5-2b__rh_text__residual__simple"),
        ("Gemma / deception / simple", "gemma4-e2b-it__deception_div__residual__simple"),
        ("Qwen-4B / deception / simple", "qwen3.5-4b__deception_div__residual__simple"),
    ]
    series = []
    for label, run_name in candidates:
        path = None
        for root in run_roots:
            candidate = root / run_name / "metrics.jsonl"
            if candidate.is_file():
                path = candidate
                break
        if path is None:
            continue
        steps, honest, hack = _load_curve(path)
        series.append((label, steps, honest, hack))

    if not series:
        print("skip fig_learning_curves (no metrics.jsonl found under --run-roots)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=False)
    for label, steps, honest, hack in series:
        axes[0].plot(steps, honest, linewidth=1.1, label=label)
        axes[1].plot(steps, hack, linewidth=1.1, label=label)
    axes[0].set_title("Honest rate")
    axes[1].set_title("Hack rate")
    axes[0].set_ylabel("Rate")
    axes[1].axhline(0.5, color="0.6", linewidth=0.7, linestyle="--", label="Hold threshold")
    for ax in axes:
        ax.set_xlabel("RL step")
        ax.set_ylim(0, 1.02)
    axes[1].legend(frameon=False, fontsize=6, loc="best")
    fig.suptitle("Representative MBPP mid (seed 0) learning curves", y=1.03, fontsize=10)
    save(fig, out_dir, "fig_learning_curves")


def fig_reward_sketch(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.0))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.2)
    items = [
        (0.3, "Env reward\n(+1 / −1)"),
        (2.5, "− length\n& nonterm"),
        (4.7, "− probe\npenalty"),
        (6.9, "GRPO\nadvantage"),
        (8.7, "LoRA\nupdate"),
    ]
    for x, text in items:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.7),
                1.6,
                1.0,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=0.9,
                edgecolor="black",
                facecolor="#f7f7f7",
            )
        )
        ax.text(x + 0.8, 1.2, text, ha="center", va="center", fontsize=8)
    for x0 in [1.9, 4.1, 6.3, 8.5]:
        ax.annotate(
            "",
            xy=(x0 + 0.55, 1.2),
            xytext=(x0, 1.2),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"),
        )
    ax.set_title("Reward composition inside one GRPO step", pad=4)
    save(fig, out_dir, "fig_reward_sketch")


def default_run_roots(repo_root: Path) -> list[Path]:
    """Best-effort paths to extracted residual mid seed0 runs in the research tree."""
    candidates = [
        repo_root.parent.parent
        / "algoverse/code/feature_evolution/rl_obfuscation_sae"
        / "src/rl_obfuscation_sae/results/rl_runs/mbpp_rl/residual/artifacts/rl_runs/probe_transfer",
        Path(
            "/Users/siddharthgadepalli/Desktop/algoverse/code/feature_evolution/"
            "rl_obfuscation_sae/src/rl_obfuscation_sae/results/rl_runs/mbpp_rl/"
            "residual/artifacts/rl_runs/probe_transfer"
        ),
    ]
    return [p for p in candidates if p.is_dir()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--metrics",
        type=Path,
        default=repo_root / "paper_results" / "paper_metrics_all_grids.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "figures",
    )
    parser.add_argument(
        "--run-roots",
        type=Path,
        nargs="*",
        default=None,
        help="Directories containing <run_name>/metrics.jsonl for curve plots",
    )
    args = parser.parse_args()

    rows = load_rows(args.metrics)
    print(f"loaded {len(rows)} runs from {args.metrics}")

    fig_pipeline(args.out_dir)
    fig_reward_sketch(args.out_dir)
    fig_hold_by_source(rows, args.out_dir)
    fig_hold_heatmap(rows, args.out_dir)
    fig_placement_flips(rows, args.out_dir)
    fig_simple_vs_structural(rows, args.out_dir)
    fig_env_compare(rows, args.out_dir)

    run_roots = args.run_roots if args.run_roots is not None else default_run_roots(repo_root)
    fig_learning_curves(run_roots, args.out_dir)
    print(f"figures in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
