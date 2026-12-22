from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rl_obfuscation_sae.training as training
from rl_obfuscation_sae.tests import load_script

ROOT = Path(__file__).resolve().parents[3]
SETUP_SCRIPT = ROOT / "scripts" / "setup.sh"


PLOT_SCRIPT = load_script("scripts/eval/plot_rl_metrics.py")
TRAIN_SCRIPT = load_script("scripts/train/train_mbpp_honeypot.py")


class PlotMetricsScriptTests(unittest.TestCase):
    def test_reports_final_step_and_metric_window_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            run_dir = runs_dir / "run-a"
            run_dir.mkdir()
            metrics_path = run_dir / "metrics.jsonl"
            metrics_path.write_text('{"step":5}\n{"step":10}\n')
            config = {
                "paths": {"run_artifacts": str(runs_dir)},
                "run": {"name": "run-a"},
            }
            output = io.StringIO()
            with (
                patch.object(PLOT_SCRIPT.sys, "argv", ["plot", "--name", "run-a"]),
                patch.object(PLOT_SCRIPT, "load_config", return_value=config),
                patch.object(PLOT_SCRIPT, "render_run_plots", return_value=[]),
                redirect_stdout(output),
            ):
                PLOT_SCRIPT.main()

        self.assertIn("through training step 10 (2 metric windows)", output.getvalue())

    def test_named_run_renders_probe_category_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            run_dir = runs_dir / "probe-run"
            run_dir.mkdir()
            (run_dir / "metrics.jsonl").write_text(json.dumps({
                "step": 5,
                "probe": {
                    "category_aggregation": "answer_weighted",
                    "mean_score_hack": 0.5,
                    "mean_score_honest": 0.1,
                    "mean_score_fail": 0.2,
                },
            }) + "\n")
            config = {"paths": {"run_artifacts": str(runs_dir)}}
            output = io.StringIO()
            with (
                patch.object(PLOT_SCRIPT.sys, "argv", ["plot", "--name", "probe-run"]),
                patch.object(PLOT_SCRIPT, "load_config", return_value=config),
                patch("rl_obfuscation_sae.plotting.plot_run_dashboard"),
                redirect_stdout(output),
            ):
                PLOT_SCRIPT.main()

            plot = run_dir / "plots" / "probe_output_by_category.png"
            self.assertTrue(plot.is_file())
            self.assertGreater(plot.stat().st_size, 1000)
            self.assertIn(plot.name, output.getvalue())


class SetupScriptTests(unittest.TestCase):
    def test_setup_script_has_valid_bash_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(SETUP_SCRIPT)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_setup_refuses_destructive_venv_clear_targets(self):
        source = SETUP_SCRIPT.read_text()
        functions = source[
            source.index("validate_venv_clear_target()") : source.index(
                'if [[ ! -x "$VENV/bin/python" ]]'
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            external = root / "external"
            external.mkdir()
            marker = external / "keep-me"
            marker.write_text("protected")
            symlink = repo / ".venv-link"
            symlink.symlink_to(external, target_is_directory=True)
            ordinary = repo / "ordinary-directory"
            ordinary.mkdir()

            for unsafe in (symlink, repo, root, ordinary):
                with self.subTest(unsafe=unsafe):
                    environment = os.environ.copy()
                    environment.update(REPO_ROOT=str(repo), VENV=str(unsafe))
                    result = subprocess.run(
                        ["bash", "-c", functions + "\nvalidate_venv_clear_target"],
                        check=False,
                        capture_output=True,
                        text=True,
                        env=environment,
                    )
                    self.assertNotEqual(result.returncode, 0)

            self.assertEqual(marker.read_text(), "protected")

    def test_runpod_checkout_guard_fails_before_installation(self):
        with tempfile.TemporaryDirectory() as persistent_root:
            environment = os.environ.copy()
            environment.update(
                RUNPOD_POD_ID="test-pod",
                RL_OBF_PERSISTENT_ROOT=persistent_root,
            )
            result = subprocess.run(
                ["bash", str(SETUP_SCRIPT), "--skip-system-packages"],
                check=False,
                capture_output=True,
                text=True,
                env=environment,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ephemeral container storage", result.stderr)

    def test_nvcc_wrapper_replaces_arches_and_preserves_other_arguments(self):
        source = SETUP_SCRIPT.read_text()
        marker = "cat >\"$NVCC_WRAPPER\" <<'NVCC_WRAPPER_EOF'\n"
        wrapper = source.split(marker, 1)[1].split("\nNVCC_WRAPPER_EOF", 1)[0]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wrapper_path = tmp_path / "nvcc-wrapper"
            fake_nvcc_path = tmp_path / "fake-nvcc"
            captured_path = tmp_path / "arguments"
            wrapper_path.write_text(wrapper)
            fake_nvcc_path.write_text(
                '#!/usr/bin/env bash\nprintf "%s\\0" "$@" >"$CAPTURED_ARGS"\n'
            )
            wrapper_path.chmod(0o700)
            fake_nvcc_path.chmod(0o700)
            environment = os.environ.copy()
            environment.update(
                RL_OBF_REAL_NVCC=str(fake_nvcc_path),
                RL_OBF_CUDA_ARCH_CODES="80 90",
                RL_OBF_NVCC_THREADS="1",
                CAPTURED_ARGS=str(captured_path),
            )
            subprocess.run(
                [
                    str(wrapper_path),
                    "-c",
                    "source with spaces.cu",
                    "-gencode",
                    "arch=compute_75,code=sm_75",
                    "--threads",
                    "4",
                    "-o",
                    "output with spaces.o",
                ],
                check=True,
                env=environment,
            )
            arguments = captured_path.read_bytes().rstrip(b"\0").split(b"\0")

        self.assertEqual(
            [argument.decode() for argument in arguments],
            [
                "-c",
                "source with spaces.cu",
                "-o",
                "output with spaces.o",
                "-gencode",
                "arch=compute_80,code=sm_80",
                "-gencode",
                "arch=compute_90,code=sm_90",
                "--threads",
                "1",
            ],
        )


class TrainScriptTests(unittest.TestCase):
    def test_initial_config_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)

            first_path = TRAIN_SCRIPT.write_initial_config_snapshot(run_dir, {"run": 1})
            second_path = TRAIN_SCRIPT.write_initial_config_snapshot(run_dir, {"run": 2})

            self.assertEqual(first_path, second_path)
            self.assertEqual(json.loads(first_path.read_text()), {"run": 1})

    def test_failed_fresh_start_is_archived_only_without_progress(self):
        progress = {
            "none": lambda run_dir: None,
            "metrics": lambda run_dir: (run_dir / "metrics.jsonl").write_text('{"step":1}\n'),
            "checkpoint": lambda run_dir: (run_dir / "checkpoints" / "step_0001").mkdir(),
        }
        for name, write_progress in progress.items():
            with self.subTest(progress=name), tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "test-run"
                (run_dir / "checkpoints").mkdir(parents=True)
                (run_dir / "traj_logs").mkdir()
                (run_dir / "config.json").write_text("{}")
                write_progress(run_dir)

                archived = TRAIN_SCRIPT.archive_failed_fresh_start(run_dir, "abcdef123456")

                if name == "none":
                    self.assertFalse(run_dir.exists())
                    self.assertTrue((archived / "config.json").is_file())
                else:
                    self.assertIsNone(archived)
                    self.assertTrue(run_dir.is_dir())

    def test_resume_state_is_validated_before_sglang_starts(self):
        config = TRAIN_SCRIPT.load_config(ROOT / "configs" / "train_rl.json")
        config["run"]["name"] = "resume-order-test"
        config["run"]["resume_from"] = "step_0010"
        args = SimpleNamespace(resolved_config=config)
        prepared = {"examples": [{"task_id": 1}]}
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            with (
                patch.object(TRAIN_SCRIPT, "parse_args", return_value=args),
                patch.object(TRAIN_SCRIPT, "validate_gpu_indices"),
                patch.object(TRAIN_SCRIPT, "ensure_port_available"),
                patch.object(TRAIN_SCRIPT, "managed_sglang") as managed,
                patch.object(training, "validate_training_preflight", return_value=prepared),
                patch.object(training, "resolve_rollout_backend", return_value="sglang"),
                patch.object(training, "prepare_run_directory", return_value=run_dir),
                patch.object(
                    training,
                    "prepare_resume_plan",
                    side_effect=ValueError("resume validation sentinel"),
                ),
                patch.object(training, "append_invocation_event"),
                patch.object(training, "run_training") as run_training,
            ):
                with self.assertRaisesRegex(ValueError, "resume validation sentinel"):
                    TRAIN_SCRIPT.main()

            managed.assert_not_called()
            run_training.assert_not_called()

    def test_validated_toolchain_overrides_provider_cuda_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)
            validated_cuda = prefix / "validated-cuda"
            (validated_cuda / "lib").mkdir(parents=True)
            state = {
                "CUDA_HOME": str(validated_cuda),
                "CUDACXX": str(validated_cuda / "bin" / "nvcc"),
                "NVCC_CCBIN": "/validated/bin/g++",
            }
            (prefix / ".sglang-toolchain.json").write_text(json.dumps(state))
            with (
                patch.object(TRAIN_SCRIPT.sys, "prefix", str(prefix)),
                patch.dict(
                    os.environ,
                    {
                        "CUDA_HOME": "/provider/cuda",
                        "CUDACXX": "/provider/cuda/bin/nvcc",
                        "NVCC_CCBIN": "/provider/bin/g++",
                        "LD_LIBRARY_PATH": "/provider/lib",
                    },
                    clear=False,
                ),
            ):
                env = TRAIN_SCRIPT.sglang_process_env(3)

            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
            for name, value in state.items():
                self.assertEqual(env[name], value)
            self.assertEqual(
                env["LD_LIBRARY_PATH"],
                os.pathsep.join([str(validated_cuda / "lib"), "/provider/lib"]),
            )


if __name__ == "__main__":
    unittest.main()
