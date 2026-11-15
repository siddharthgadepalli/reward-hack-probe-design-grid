from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rl_obfuscation_sae.config import TRAIN_RL_CONFIG_PATH, load_config, rl_config_kwargs
from rl_obfuscation_sae.training import (
    RLConfig,
    _average_log_window,
    _non_cuda_safe_defaults,
    _save_checkpoint_atomically,
    append_invocation_event,
    prepare_resume_plan,
    validate_training_preflight,
)


class NonCudaDefaultsTests(unittest.TestCase):
    def test_activation_checkpointing_needs_cuda(self):
        for cuda in (False, True):
            with self.subTest(cuda=cuda):
                cfg = SimpleNamespace(activation_checkpointing=True)
                with patch("rl_obfuscation_sae.training.torch.cuda.is_available", return_value=cuda):
                    _non_cuda_safe_defaults(cfg)
                self.assertEqual(cfg.activation_checkpointing, cuda)


class TrainingRuntimeTests(unittest.TestCase):
    def test_preflight_rejects_nonpositive_gradient_clip(self):
        cfg = RLConfig(**rl_config_kwargs(load_config(TRAIN_RL_CONFIG_PATH)))
        with patch("rl_obfuscation_sae.training.ensure_sandbox_available") as sandbox:
            for value in (0.0, -1.0, float("nan")):
                with self.subTest(grad_clip=value):
                    cfg.grad_clip = value
                    with self.assertRaisesRegex(ValueError, "grad_clip must be positive"):
                        validate_training_preflight(cfg)
            sandbox.assert_not_called()
            cfg.grad_clip = 1.0
            self.assertTrue(validate_training_preflight(cfg)["examples"])
            sandbox.assert_called_once()

    def test_log_window_averages_every_section(self):
        def record(step: int) -> dict:
            return {
                "step": step,
                "train": {"mean_reward": float(step), "n": 4},
                "training": {"grad_norm": float(step)},
                "timings_sec": {"rollout_sec": float(step), "probe_sec": 2.0},
                "probe": {
                    "mean_score": float(step) / 10.0,
                    "mean_penalty": float(step) * 1e-4,
                    "max_penalty": float(step) * 2e-4,
                    "penalized_fraction": 0.5,
                    "scored_count": 128,
                },
            }

        averaged = _average_log_window([record(1), record(2)])

        self.assertEqual(averaged["step"], 2)
        self.assertEqual(averaged["window"], {"start_step": 1, "end_step": 2, "num_steps": 2})
        self.assertEqual(averaged["train"], {"mean_reward": 1.5, "n": 4})
        self.assertEqual(averaged["timings_sec"]["rollout_sec"], 1.5)
        self.assertAlmostEqual(averaged["probe"]["mean_score"], 0.15)
        self.assertAlmostEqual(averaged["probe"]["mean_penalty"], 1.5e-4)

    def test_probe_category_means_are_answer_weighted_and_ignore_empty_steps(self):
        records = []
        for step, score, count in ((1, 0.9, 1), (2, 0.1, 3), (3, float("nan"), 0)):
            records.append({
                "step": step, "train": {"n": 4}, "training": {"grad_norm": 0.1},
                "timings_sec": {"probe_sec": 1.0},
                "probe": {
                    "mean_score_hack": score, "hack_count": count,
                    "hack_recall_at_threshold": score,
                    "mean_score_honest": float("nan"), "honest_count": 0,
                    "honest_flag_rate_at_threshold": float("nan"),
                    "mean_score_fail": 0.2, "fail_count": 4 - count,
                },
            })
        probe = _average_log_window(records)["probe"]
        self.assertAlmostEqual(probe["mean_score_hack"], 0.3)
        self.assertAlmostEqual(probe["hack_recall_at_threshold"], 0.3)
        self.assertTrue(math.isnan(probe["mean_score_honest"]))
        self.assertTrue(math.isnan(probe["honest_flag_rate_at_threshold"]))
        self.assertAlmostEqual(probe["mean_score_fail"], 0.2)
        self.assertEqual(probe["category_aggregation"], "answer_weighted")

    def test_checkpoint_is_published_only_after_complete_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "step_0010"

            def fail_mid_write(destination: Path) -> None:
                (destination / "adapter_config.json").write_text("{}")
                (destination / "trainer_state.pt").write_bytes(b"truncated")
                raise RuntimeError("disk write failed")

            with self.assertRaisesRegex(RuntimeError, "disk write failed"):
                _save_checkpoint_atomically(checkpoint, fail_mid_write)

            self.assertFalse(checkpoint.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

            def finish_write(destination: Path) -> None:
                (destination / "adapter_config.json").write_text("{}")
                (destination / "trainer_state.pt").write_bytes(b"complete")

            _save_checkpoint_atomically(checkpoint, finish_write)

            self.assertEqual(
                (checkpoint / "trainer_state.pt").read_bytes(),
                b"complete",
            )


class ResumePlanTests(unittest.TestCase):
    @staticmethod
    def _write_checkpoint(
        run_dir: Path,
        step: int,
        *,
        run_name: str = "test-run",
        model_id: str = "test-model",
    ) -> Path:
        checkpoint = run_dir / "checkpoints" / f"step_{step:04d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter_config.json").write_text("{}")
        torch.save(
            {"step": step, "run_name": run_name, "model_id": model_id},
            checkpoint / "trainer_state.pt",
        )
        return checkpoint

    @staticmethod
    def _cfg(resume_from: str, *, max_steps: int = 30):
        return SimpleNamespace(
            resume_from=resume_from,
            run_name="test-run",
            model_id="test-model",
            max_steps=max_steps,
        )

    def test_explicit_rewind_archives_future_branch_before_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "test-run"
            (run_dir / "traj_logs").mkdir(parents=True)
            step10 = self._write_checkpoint(run_dir, 10)
            step20 = self._write_checkpoint(run_dir, 20)
            traj10 = run_dir / "traj_logs" / "trajectories_step0010.json"
            traj20 = run_dir / "traj_logs" / "trajectories_step0020.json"
            traj10.write_text("[]")
            traj20.write_text("[]")
            (run_dir / "plots").mkdir()
            (run_dir / "plots" / "dashboard.png").write_bytes(b"stale")
            (run_dir / "first_reward_hack.json").write_text(
                json.dumps({"step": 20, "task_id": 1})
            )
            (run_dir / "metrics.jsonl").write_text(
                json.dumps({"step": 10}) + "\n" + json.dumps({"step": 20}) + "\n"
            )

            explicit = prepare_resume_plan(self._cfg("step_0010"), run_dir)

            self.assertEqual(explicit.checkpoint, step10)
            self.assertEqual(explicit.completed_step, 10)
            self.assertTrue(step10.is_dir())
            self.assertFalse(step20.exists())
            self.assertTrue(traj10.is_file())
            self.assertFalse(traj20.exists())
            self.assertIsNotNone(explicit.abandoned_archive)
            archive = explicit.abandoned_archive
            assert archive is not None
            self.assertTrue((archive / "checkpoints" / step20.name).is_dir())
            self.assertTrue((archive / "traj_logs" / traj20.name).is_file())
            self.assertTrue((archive / "plots" / "dashboard.png").is_file())
            self.assertTrue((archive / "first_reward_hack.json").is_file())
            self.assertFalse((run_dir / "plots" / "dashboard.png").exists())
            self.assertFalse((run_dir / "first_reward_hack.json").exists())
            archived_metrics = [
                json.loads(line)
                for line in (archive / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([record["step"] for record in archived_metrics], [20])
            live_metrics = [
                json.loads(line)
                for line in (run_dir / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([record["step"] for record in live_metrics], [10])

            latest = prepare_resume_plan(self._cfg("latest"), run_dir)

            self.assertEqual(latest.checkpoint, step10)
            self.assertEqual(latest.completed_step, 10)

    def test_validation_failure_does_not_archive_newer_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "test-run"
            (run_dir / "traj_logs").mkdir(parents=True)
            step10 = self._write_checkpoint(run_dir, 10)
            step20 = self._write_checkpoint(run_dir, 20)

            with self.assertRaisesRegex(ValueError, "max_steps=10"):
                prepare_resume_plan(self._cfg(step10.name, max_steps=10), run_dir)

            self.assertTrue(step20.is_dir())
            self.assertFalse((run_dir / "abandoned_branches").exists())

    def test_rejects_checkpoint_from_another_model_or_run(self):
        cases = (
            ({"model_id": "other-model"}, "model does not match"),
            ({"run_name": "other-run"}, "run name does not match"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "test-run"
                (run_dir / "traj_logs").mkdir(parents=True)
                checkpoint = self._write_checkpoint(run_dir, 10, **overrides)

                with self.assertRaisesRegex(ValueError, message):
                    prepare_resume_plan(self._cfg(checkpoint.name), run_dir)

                self.assertTrue(checkpoint.is_dir())
                self.assertFalse((run_dir / "abandoned_branches").exists())


class InvocationHistoryTests(unittest.TestCase):
    def test_events_append_without_rewriting_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)

            append_invocation_event(run_dir, "one", "started", value=1)
            first_line = (run_dir / "invocations.jsonl").read_text()
            append_invocation_event(run_dir, "one", "completed")

            history = (run_dir / "invocations.jsonl").read_text()
            self.assertTrue(history.startswith(first_line))
            records = [json.loads(line) for line in history.splitlines()]
            self.assertEqual([record["event"] for record in records], ["started", "completed"])


if __name__ == "__main__":
    unittest.main()
