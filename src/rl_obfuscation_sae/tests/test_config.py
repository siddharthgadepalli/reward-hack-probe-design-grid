from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from rl_obfuscation_sae.config import (
    REPO_ROOT,
    _local_model_is_complete,
    apply_config_overrides,
    load_config,
    parse_workflow_args,
    repo_path,
    rl_config_kwargs,
)


class ConfigOverrideTests(unittest.TestCase):
    def test_seed_override_reaches_training_config(self):
        config = load_config(REPO_ROOT / "configs/train_rl.json")
        updated = apply_config_overrides(config, ["run.seed=17"])
        self.assertEqual(rl_config_kwargs(updated)["seed"], 17)

    def test_escaped_dot_reaches_literal_key(self):
        config = {"models": {"qwen3.5-4b": "old"}}

        updated = apply_config_overrides(
            config,
            [r"models.qwen3\.5-4b=new"],
        )

        self.assertEqual(updated["models"]["qwen3.5-4b"], "new")
        self.assertEqual(config["models"]["qwen3.5-4b"], "old")

    def test_trailing_escape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "trailing escape"):
            apply_config_overrides({"run": {"name": "x"}}, ["run.name\\=x"])


class LocalModelCompletenessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.model_dir = Path(self.temporary.name)
        (self.model_dir / "config.json").write_text("{}")

    def tearDown(self):
        self.temporary.cleanup()

    def test_config_only_directory_is_incomplete(self):
        self.assertFalse(_local_model_is_complete(self.model_dir))

    def test_single_weight_file_is_complete(self):
        (self.model_dir / "model.safetensors").touch()
        self.assertTrue(_local_model_is_complete(self.model_dir))

    def test_index_requires_every_referenced_shard(self):
        (self.model_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors",
                    }
                }
            )
        )
        (self.model_dir / "model-00001-of-00002.safetensors").touch()
        self.assertFalse(_local_model_is_complete(self.model_dir))
        (self.model_dir / "model-00002-of-00002.safetensors").touch()
        self.assertTrue(_local_model_is_complete(self.model_dir))


class RepoPathTests(unittest.TestCase):
    def test_relative_path_resolves_under_repo(self):
        self.assertEqual(repo_path("configs/train_rl.json"), REPO_ROOT / "configs/train_rl.json")

    def test_other_absolute_paths_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(repo_path(tmp), Path(tmp))
        self.assertEqual(repo_path("/nonexistent/probe.npz"), Path("/nonexistent/probe.npz"))


class WorkflowConfigTests(unittest.TestCase):
    def test_shared_settings_are_inherited(self):
        rl = load_config()
        self.assertEqual(rl["probe"]["checkpoint"], "")
        for name in ("train_probe",):
            workflow = load_config(REPO_ROOT / "configs" / f"{name}.json")
            for section in ("models", "execution", "dataset", "paths"):
                self.assertEqual(workflow[section], rl[section])

    def test_config_defaults_cli_precedence_and_choices(self):
        def parser():
            result = argparse.ArgumentParser()
            result.add_argument("--steps", type=int)
            result.add_argument("--kind", choices=("linear", "structural"))
            result.add_argument("--data")
            return result

        with tempfile.TemporaryDirectory() as tmp:
            canonical, custom = Path(tmp) / "canonical.json", Path(tmp) / "custom.json"
            canonical.write_text(json.dumps({"training": {"steps": 100, "kind": "linear"}}))
            custom.write_text(json.dumps({"training": {"steps": 20, "data": "input"}}))
            args = parse_workflow_args(parser(), "training", canonical,
                                       required=("data",), argv=["--config", str(custom)])
            self.assertEqual((args.steps, args.kind, args.data), (20, "linear", "input"))
            args = parse_workflow_args(parser(), "training", canonical,
                                       argv=["--config", str(custom), "--steps", "5"])
            self.assertEqual(args.steps, 5)
            custom.write_text("{}")
            args = parse_workflow_args(parser(), "training", canonical,
                                       argv=["--config", str(custom)])
            self.assertEqual((args.steps, args.kind), (100, "linear"))
            custom.write_text(json.dumps({"training": {"kind": "typo"}}))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_workflow_args(parser(), "training", canonical,
                                    argv=["--config", str(custom)])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_workflow_args(parser(), "training", canonical, required=("data",), argv=[])


if __name__ == "__main__":
    unittest.main()
