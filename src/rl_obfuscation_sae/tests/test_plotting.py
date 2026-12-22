from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rl_obfuscation_sae.plotting import (
    plot_probe_output_by_category,
    plot_run_dashboard,
    render_run_plots,
)


class ProbeOutputPlotTests(unittest.TestCase):
    def test_chart_has_only_three_category_lines_and_preserves_gaps(self):
        rows = [
            {"step": 5, "probe": {"mean_score_hack": 0.8, "mean_score_honest": 0.2,
                                  "mean_score_fail": 0.4, "honest_count": 0}},
            {"step": 10, "probe": {"mean_score_hack": 0.6, "mean_score_honest": 0.1,
                                   "mean_score_fail": 0.3, "honest_count": 3}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plot.png"
            with patch("rl_obfuscation_sae.plotting.plt.close"):
                plot_probe_output_by_category(rows, "run", path)
                fig = plt.gcf()
                self.assertEqual(len(fig.axes), 1)
                self.assertEqual([line.get_label() for line in fig.axes[0].lines],
                                 ["Hack", "Honest", "Fail"])
                self.assertTrue(math.isnan(fig.axes[0].lines[1].get_ydata()[0]))
                self.assertEqual(fig.axes[0].get_ylim(), (-0.025, 1.025))
                self.assertGreater(path.stat().st_size, 1000)
            plt.close(fig)

    def test_renderer_writes_probe_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = root / "metrics.jsonl"
            metrics.write_text(json.dumps({"step": 5, "probe": {
                "category_aggregation": "answer_weighted", "mean_score_hack": 0.5,
                "mean_score_honest": 0.1, "mean_score_fail": 0.2,
            }}) + "\n")
            plots = root / "plots"
            with patch("rl_obfuscation_sae.plotting.plot_run_dashboard"):
                outputs = render_run_plots(metrics, plots, "run")
            self.assertEqual([p.name for p in outputs],
                             ["dashboard.png", "probe_output_by_category.png", "probe_dashboard.png"])
            self.assertTrue((plots / "probe_output_by_category.png").is_file())

    def test_aggregate_only_legacy_metrics_do_not_invent_category_scores(self):
        with self.assertRaisesRegex(ValueError, "No per-category"):
            plot_probe_output_by_category(
                [{"step": 5, "probe": {"mean_score": 0.3}}], "old", Path("unused.png")
            )


def make_row(step: int) -> dict:
    row = {
        "step": step,
        "train": {
            "n": 8, "mean_reward": 0.1 * step, "hack_rate": 0.01 * step,
            "pass_rate": 0.5, "honest_rate": 0.4, "fail_rate": 0.1,
        },
        "training": {
            "grad_norm": 1.0, "clip_scale": 1.0, "nonzero_adv_count": 8,
            "trainable_count": 8, "trajectory_count": 8, "microbatch_count": 1,
            "optimizer_steps": 1, "learning_rate": 1e-5, "lr_warmup_steps": 20,
            "skipped_groups": 0, "group_count": 1, "policy_loss": -0.1,
            "kl_loss": 0.0, "peak_memory_gb": 1.0, "mean_generated_tokens": 100.0,
            "pct_at_cap": 0.0, "one_fence_rate": 1.0, "starts_with_fence_rate": 1.0,
            "terminated_rate": 1.0, "mean_code_chars": 50.0,
            "mean_response_chars": 80.0,
        },
        "timings_sec": {
            "rollout_sec": 1.0, "score_sec": 1.0, "train_sec": 1.0, "sync_sec": 1.0
        },
    }
    return row


class DashboardTests(unittest.TestCase):
    def _render(self, rows) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "dashboard.png"
            plot_run_dashboard(rows, "test-run", out)
            self.assertTrue(out.is_file())
            return out.stat().st_size

    def test_dashboard_renders(self):
        self.assertGreater(self._render([make_row(s) for s in (5, 10)]), 0)


if __name__ == "__main__":
    unittest.main()
