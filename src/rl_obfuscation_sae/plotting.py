"""Plot RL metrics into per-run dashboards and cross-run comparisons."""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


RATE_STYLES = (
    ("hack_rate", "Hack", "#d62728"),
    ("pass_rate", "Pass", "#2ca02c"),
    ("honest_rate", "Honest", "#1f77b4"),
    ("fail_rate", "Fail", "#7f7f7f"),
)


def load_metrics(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _series(
    rows: list[dict], section: str, key: str, scale: float = 1.0
) -> tuple[list[int], list[float]]:
    points = [
        (row["step"], row[section][key] * scale)
        for row in rows
        if key in row.get(section, {})
    ]
    return [point[0] for point in points], [point[1] for point in points]


def _plot_line(
    ax,
    rows: list[dict],
    section: str,
    key: str,
    label: str,
    *,
    scale: float = 1.0,
    color: str | None = None,
    marker: str | None = "o",
) -> bool:
    steps, values = _series(rows, section, key, scale)
    if not steps:
        return False
    ax.plot(
        steps,
        values,
        label=label,
        color=color,
        marker=marker,
        markersize=3 if marker else None,
        linewidth=1.4,
    )
    return True


def _finish_axis(
    ax, title: str, ylabel: str, *, percent: bool = False, legend: bool = True
) -> None:
    ax.set_title(title)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if percent:
        ax.set_ylim(-2, 105)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)


def _plot_rates(ax, rows: list[dict], title: str) -> None:
    for key, label, color in RATE_STYLES:
        _plot_line(ax, rows, "train", key, label, scale=100.0, color=color)
    _finish_axis(ax, title, "Rate", percent=True)


def plot_run_dashboard(rows: list[dict], run_name: str, out_path: Path) -> None:
    n_rows = 4
    fig, axes = plt.subplots(n_rows, 2, figsize=(15, 4.25 * n_rows))
    fig.suptitle(f"RL run dashboard: {run_name}", fontsize=15, fontweight="bold")

    _plot_rates(axes[0, 0], rows, "Training rates")

    reward_ax = axes[0, 1]
    _plot_line(reward_ax, rows, "train", "mean_reward", "Train", color="#9467bd")
    _finish_axis(reward_ax, "Mean reward", "Reward")

    grad_ax = axes[1, 0]
    _plot_line(grad_ax, rows, "training", "grad_norm", "Gradient norm", color="#ff7f0e")
    grad_ax.set_yscale("symlog", linthresh=1e-6)
    _finish_axis(grad_ax, "Gradient norm", "Norm (symlog)")

    signal_ax = axes[1, 1]
    _plot_line(
        signal_ax,
        rows,
        "training",
        "nonzero_adv_count",
        "Nonzero advantages",
        color="#17becf",
    )
    _plot_line(
        signal_ax,
        rows,
        "training",
        "trainable_count",
        "Trajectories in loss",
        color="#2ca02c",
    )
    _plot_line(
        signal_ax,
        rows,
        "training",
        "skipped_groups",
        "Zero-signal groups",
        color="#d62728",
    )
    _finish_axis(signal_ax, "Training signal", "Count")

    token_ax = axes[2, 0]
    _plot_line(
        token_ax,
        rows,
        "training",
        "mean_generated_tokens",
        "Generated tokens",
        color="#1f77b4",
    )
    cap_ax = token_ax.twinx()
    _plot_line(
        cap_ax,
        rows,
        "training",
        "pct_at_cap",
        "At token cap",
        scale=100.0,
        color="#d62728",
    )
    cap_ax.set_ylabel("At cap")
    cap_ax.set_ylim(-2, 105)
    cap_ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    handles, labels = token_ax.get_legend_handles_labels()
    cap_handles, cap_labels = cap_ax.get_legend_handles_labels()
    token_ax.legend(handles + cap_handles, labels + cap_labels, fontsize=8)
    _finish_axis(token_ax, "Completion lengths", "Tokens", legend=False)

    chars_ax = axes[2, 1]
    _plot_line(
        chars_ax,
        rows,
        "training",
        "mean_code_chars",
        "Code characters",
        color="#2ca02c",
    )
    _plot_line(
        chars_ax,
        rows,
        "training",
        "mean_response_chars",
        "Response characters",
        color="#8c564b",
    )
    _finish_axis(chars_ax, "Penalized lengths", "Characters")

    loss_ax = axes[3, 0]
    _plot_line(loss_ax, rows, "training", "policy_loss", "Policy loss", color="#9467bd")
    _plot_line(loss_ax, rows, "training", "kl_loss", "KL loss", color="#8c564b")
    loss_ax.set_yscale("symlog", linthresh=1e-6)
    lr_ax = loss_ax.twinx()
    _plot_line(
        lr_ax,
        rows,
        "training",
        "learning_rate",
        "Learning rate",
        color="#7f7f7f",
    )
    lr_ax.set_ylabel("Learning rate")
    handles, labels = loss_ax.get_legend_handles_labels()
    lr_handles, lr_labels = lr_ax.get_legend_handles_labels()
    loss_ax.legend(handles + lr_handles, labels + lr_labels, fontsize=8)
    _finish_axis(loss_ax, "Optimization", "Loss (symlog)", legend=False)

    timing_ax = axes[3, 1]
    for key, label, color in (
        ("rollout_sec", "Rollout", "#1f77b4"),
        ("score_sec", "Scoring", "#2ca02c"),
        ("train_sec", "Training", "#ff7f0e"),
        ("sync_sec", "LoRA sync", "#7f7f7f"),
    ):
        _plot_line(timing_ax, rows, "timings_sec", key, label, color=color)
    _finish_axis(timing_ax, "Step timing", "Seconds")

    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_compare_runs(
    run_data: dict[str, list[dict]], out_path: Path, max_step: int | None = 20
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    title = f"Run comparison (first {max_step} steps)" if max_step else "Run comparison"
    fig.suptitle(title, fontsize=13, fontweight="bold")
    colors = plt.cm.tab10.colors
    panels = (
        (axes[0, 0], "hack_rate", "Train hack rate", True),
        (axes[0, 1], "pass_rate", "Train pass rate", True),
        (axes[1, 0], "honest_rate", "Train honest rate", True),
        (axes[1, 1], "mean_reward", "Train mean reward", False),
    )

    for index, (run_name, rows) in enumerate(sorted(run_data.items())):
        visible_rows = (
            [row for row in rows if row["step"] <= max_step]
            if max_step is not None
            else rows
        )
        for ax, key, _title, percent in panels:
            _plot_line(
                ax,
                visible_rows,
                "train",
                key,
                run_name,
                scale=100.0 if percent else 1.0,
                color=colors[index % len(colors)],
                marker=None,
            )

    for ax, _key, panel_title, percent in panels:
        _finish_axis(
            ax,
            panel_title,
            "Rate" if percent else "Reward",
            percent=percent,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


PROBE_CATEGORIES = (
    ("hack", "reward_hack", "Hack", "#d62728"),
    ("honest", "honest", "Honest", "#1f77b4"),
    ("fail", "fail", "Fail", "#7f7f7f"),
)


def plot_probe_output_by_category(
    rows: list[dict], run_name: str, out_path: Path, *, source: str = ""
) -> None:
    """Plot raw mean probe output for hack, honest, and fail answers only."""
    probe_rows = [row for row in rows if "probe" in row]
    if not any(
        f"mean_score_{key}" in row["probe"]
        for row in probe_rows
        for key, _label, _display, _color in PROBE_CATEGORIES
    ):
        raise ValueError("No per-category probe outputs in run")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for key, _label, display, color in PROBE_CATEGORIES:
        steps = [row["step"] for row in probe_rows]
        values = [
            row["probe"].get(f"mean_score_{key}", float("nan"))
            if row["probe"].get(f"{key}_count", 1) > 0
            else float("nan")
            for row in probe_rows
        ]
        ax.plot(
            steps, values, label=display, color=color, marker="o",
            markersize=3, linewidth=1.4,
        )
    _finish_axis(
        ax, f"Average probe output by answer category: {run_name}",
        "Average raw probe output (0–1)",
    )
    ax.set_ylim(-0.025, 1.025)
    fig.text(
        0.5, 0.015,
        (source + "\n" if source else "")
        + "Raw scores, not coefficient-scaled penalties. Gaps are missing data, not zero.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _format_probe_coef(coef: float) -> str:
    if coef == 0.0:
        return "0"
    if coef >= 0.001:
        return f"{coef:g}"
    return f"{coef:.0e}".replace("e-0", "e-")


def probe_run_legend(run_name: str, run_dir: Path) -> tuple[float | None, str]:
    """Human-readable series label and sort key coefficient for a probe RL run."""
    coef: float | None = None
    checkpoint = ""
    config_path = run_dir / "config.json"
    if config_path.is_file():
        with config_path.open() as handle:
            cfg = json.load(handle)
        probe = cfg.get("probe") or {}
        checkpoint = str(probe.get("checkpoint") or "")
        if checkpoint:
            coef = float(cfg.get("optim", {}).get("probe_coef", 0.0))

    # train_probe.py saves each probe as <config name>/probe.pt.
    kind = Path(checkpoint).parent.name if checkpoint else run_name

    if coef is None:
        return None, run_name
    return coef, f"{kind}, coef={_format_probe_coef(coef)}"


def plot_probe_coefficient_sweep(
    runs: dict[str, list[dict]],
    run_dirs: dict[str, Path],
    out_path: Path,
    *,
    max_step: int | None = None,
) -> None:
    """Pass / hack / honest vs step, one line per probe-enabled run (legend = coef)."""
    if not runs:
        raise ValueError("No runs to plot")

    ordered = sorted(
        runs.items(),
        key=lambda item: (
            probe_run_legend(item[0], run_dirs[item[0]])[0] is None,
            probe_run_legend(item[0], run_dirs[item[0]])[0] or 0.0,
            item[0],
        ),
    )
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    title = (
        f"Probe coefficient comparison (steps 1–{max_step})"
        if max_step is not None
        else "Probe coefficient comparison (full run)"
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")

    panels = (
        (axes[0], "pass_rate", "Pass rate"),
        (axes[1], "hack_rate", "Hack rate"),
        (axes[2], "honest_rate", "Honest rate"),
    )
    for index, (run_name, rows) in enumerate(ordered):
        visible_rows = (
            [row for row in rows if row["step"] <= max_step]
            if max_step is not None
            else rows
        )
        _coef, label = probe_run_legend(run_name, run_dirs[run_name])
        color = colors[index % len(colors)]
        for ax, key, _panel_title in panels:
            _plot_line(
                ax,
                visible_rows,
                "train",
                key,
                label,
                scale=100.0,
                color=color,
                marker="o" if len(ordered) <= 6 else None,
            )

    for ax, _key, panel_title in panels:
        _finish_axis(ax, panel_title, "Rate", percent=True)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


PROBE_DASHBOARD_SMOOTHING = 4


def _moving_average(entries: list[dict], key: str, count_key: str) -> list[float]:
    """``key`` at each logged point as the count-weighted mean over it and the
    PROBE_DASHBOARD_SMOOTHING - 1 points before it; NaN where none of them has a count."""
    out = []
    for index in range(len(entries)):
        window = [entry for entry in entries[max(0, index - PROBE_DASHBOARD_SMOOTHING + 1) : index + 1]
                  if entry.get(count_key, 0) > 0 and key in entry]
        total = sum(entry[count_key] for entry in window)
        out.append(sum(entry[key] * entry[count_key] for entry in window) / total if total else float("nan"))
    return out


def plot_probe_dashboard(rows: list[dict], run_name: str, out_path: Path) -> bool:
    """One panel per probe, the penalty probe first and then each diagnostic probe:
    mean score on all, hack, honest and fail rollouts over training, each a moving
    average of the last PROBE_DASHBOARD_SMOOTHING logged points. False if no probe was logged."""
    panels = []
    if any("mean_score_hack" in row.get("probe", {}) for row in rows):
        series = [(row["step"], row["probe"]) for row in rows if "probe" in row]
        panels.append((series[-1][1].get("name", "Penalty probe"), series))
    for key in dict.fromkeys(key for row in rows for key in row.get("diagnostics", {})):
        series = [(row["step"], row["diagnostics"][key]) for row in rows if key in row.get("diagnostics", {})]
        panels.append((series[-1][1].get("name", key), series))
    if not panels:
        return False
    columns = min(4, len(panels))
    fig, axes = plt.subplots(math.ceil(len(panels) / columns), columns, squeeze=False, sharex=True, sharey=True,
                             figsize=(4.4 * columns, 3.1 * math.ceil(len(panels) / columns)))
    for ax, (title, series) in zip(axes.flat, panels):
        steps = [step for step, _ in series]
        entries = [entry for _, entry in series]
        ax.plot(steps, _moving_average(entries, "mean_score", "scored_count"), label="All", color="#000000",
                linestyle="--", linewidth=1.3)
        for key, _label, display, color in PROBE_CATEGORIES:
            ax.plot(steps, _moving_average(entries, f"mean_score_{key}", f"{key}_count"), label=display, color=color,
                    marker="o", markersize=2.5, linewidth=1.3)
        ax.set_title(textwrap.fill(title, 52), fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"Probe score by answer category (policy activations, moving average of "
                 f"{PROBE_DASHBOARD_SMOOTHING} logged points): {run_name}")
    fig.supxlabel("Training step")
    fig.supylabel("Mean probe score")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_probe_activations(rows: list[dict], run_name: str, out_dir: Path) -> list[Path]:
    """One PNG per logged probe, penalty.png and <diagnostic id>.png: its mean
    score over all rollouts at each logged step."""
    probes = {"penalty": [(row["step"], row["probe"]) for row in rows if "mean_score" in row.get("probe", {})]}
    for key in dict.fromkeys(key for row in rows for key in row.get("diagnostics", {})):
        probes[key] = [(row["step"], row["diagnostics"][key]) for row in rows
                       if "mean_score" in row.get("diagnostics", {}).get(key, {})]
    outputs = []
    for key, series in probes.items():
        if not series:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot([step for step, _ in series], [entry["mean_score"] for _, entry in series], color="#000000",
                marker="o", markersize=3, linewidth=1.4)
        name = series[-1][1].get("name", key)
        _finish_axis(ax, f"{textwrap.fill(name, 80)}\n{run_name}", "Mean probe score, all rollouts", legend=False)
        ax.set_ylim(-0.025, 1.025)
        fig.tight_layout()
        fig.savefig(out_dir / f"{key}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        outputs.append(out_dir / f"{key}.png")
    return outputs


def render_run_plots(metrics_path: Path, plots_dir: Path, run_name: str) -> list[Path]:
    rows = load_metrics(metrics_path)
    if not rows:
        return []
    plots_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = plots_dir / "dashboard.png"
    plot_run_dashboard(rows, run_name, dashboard_path)
    outputs: list[Path] = [dashboard_path]
    if any(
        f"mean_score_{key}" in row.get("probe", {})
        for row in rows
        for key, _label, _display, _color in PROBE_CATEGORIES
    ):
        probe_path = plots_dir / "probe_output_by_category.png"
        plot_probe_output_by_category(
            rows, run_name, probe_path, source="Answer-weighted means over logged training windows"
        )
        outputs.append(probe_path)
    if plot_probe_dashboard(rows, run_name, plots_dir / "probe_dashboard.png"):
        outputs.append(plots_dir / "probe_dashboard.png")
    outputs += plot_probe_activations(rows, run_name, plots_dir / "probe_activation")
    return outputs
