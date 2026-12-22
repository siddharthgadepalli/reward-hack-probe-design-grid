"""Regression tests for rl_obfuscation_sae."""

import importlib.util
from pathlib import Path


def load_script(path: str | Path):
    path = Path(path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    spec = importlib.util.spec_from_file_location(f"test_script_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load script {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
