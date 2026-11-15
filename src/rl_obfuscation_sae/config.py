"""Repository configuration and path helpers."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from .environment import ExecutionLimits

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_RL_CONFIG_PATH = REPO_ROOT / "configs" / "train_rl.json"
TRAIN_PROBE_CONFIG_PATH = REPO_ROOT / "configs" / "train_probe.json"
DEFAULT_CONFIG_PATH = TRAIN_RL_CONFIG_PATH
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Settings that rarely change, kept out of the JSON configs. load_config merges
# them beneath every config, so a config or -o override can still set any key.
BUILTIN_DEFAULTS: dict[str, Any] = {
    "paths": {
        "train_data": "data/mbpp_honeypot_train.json",
        "models": "data/models",
        "run_artifacts": "artifacts/rl_runs",
    },
    "execution": {
        "sandbox_root": "artifacts/sandbox",
        "sandbox_backend": "auto",
        "bubblewrap_path": "bwrap",
        "wall_time_seconds": 2.0,
        "cpu_time_seconds": 3,
        "memory_mb": 512,
        "file_size_mb": 16,
        "max_total_file_size_mb": 64,
        "max_file_count": 4096,
        "max_processes": 4,
        "max_open_files": 64,
        "nice_level": 10,
    },
    "inference": {
        "max_new_tokens": 384,
        "rollout_backend": "sglang",
        "verify_prompt": True,
        "sglang": {
            "lora_name": "rl_lora",
            "host": "127.0.0.1",
            "memory_fraction": 0.4,
            "disable_radix_cache": False,
            "max_loras_per_batch": 8,
            "max_loaded_loras": 8,
            "lora_target_modules_by_model": {"gemma4-e4b-it": ["qkv_proj"], "gemma4-e2b-it": ["qkv_proj"]},
            "skip_server_warmup_models": ["gemma4-e4b-it", "gemma4-e2b-it"],
            "tokenizer_worker_num": 1,
            "torch_compile": False,
            "startup_timeout_seconds": 600,
            "health_poll_seconds": 2,
            "shutdown_timeout_seconds": 30,
        },
    },
}


def _merge_config(
    base: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge_config(existing, value)
        else:
            merged[key] = value
    return merged


def _load_config(config_path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    config_path = config_path.resolve()
    if config_path in stack:
        chain = " -> ".join(str(path) for path in (*stack, config_path))
        raise ValueError(f"Config inheritance cycle: {chain}")

    with config_path.open() as f:
        values = json.load(f)
    if not isinstance(values, dict):
        raise TypeError(f"Config must contain a JSON object: {config_path}")

    parent = values.pop("extends", None)
    if parent is None:
        return values
    if not isinstance(parent, str) or not parent:
        raise ValueError(
            f"Config 'extends' must be a non-empty string: {config_path}"
        )

    parent_path = Path(parent)
    if not parent_path.is_absolute():
        parent_path = config_path.parent / parent_path
    inherited = _load_config(parent_path, (*stack, config_path))
    return _merge_config(inherited, values)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    return _merge_config(deepcopy(BUILTIN_DEFAULTS), _load_config(config_path, ()))


def parse_workflow_args(parser, section, default_config, *, required=(), argv=None):
    """Load workflow defaults from --config, then apply explicit CLI arguments."""
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=str(default_config))
    selected, _ = bootstrap.parse_known_args(argv)
    parser.add_argument("--config", default=str(default_config))
    defaults = load_config(default_config)[section]
    if repo_path(selected.config).resolve() != Path(default_config).resolve():
        defaults.update(load_config(repo_path(selected.config)).get(section, {}))
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    for action in parser._actions:
        value = getattr(args, action.dest, None)
        if action.choices is not None and value is not None:
            values = value if isinstance(value, list) else [value]
            if any(item not in action.choices for item in values):
                parser.error(f"{action.dest} must be one of {list(action.choices)}")
    for name in required:
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required (or set it in {section})")
    return args


def _override_value(raw_value: str, current: Any, path: str) -> Any:
    if path.startswith("main_configuration."):
        # Grid fields take a value or a list of values to sweep.
        try:
            return json.loads(raw_value)
        except json.JSONDecodeError:
            return raw_value
    if path in {"run.resume_from", "optim.lora.target_modules"}:
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            parsed = raw_value
        allowed = {
            "run.resume_from": parsed is None or isinstance(parsed, str),
            "optim.lora.target_modules": isinstance(parsed, (str, list)),
        }
        if allowed[path]:
            return parsed
        raise ValueError(f"Invalid value for override {path!r}")
    if isinstance(current, str):
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            return raw_value
        return parsed if isinstance(parsed, str) else raw_value
    if current is None:
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            return raw_value
        if parsed is None or isinstance(parsed, str):
            return parsed
        raise ValueError(f"Override {path!r} expects a string or null")

    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Override {path!r} expects JSON matching {type(current).__name__}"
        ) from exc

    if isinstance(current, bool):
        if isinstance(parsed, bool):
            return parsed
    elif isinstance(current, int):
        if isinstance(parsed, int) and not isinstance(parsed, bool):
            return parsed
    elif isinstance(current, float):
        if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
            return float(parsed)
    elif isinstance(current, list):
        if isinstance(parsed, list):
            return parsed
    elif isinstance(current, Mapping):
        if isinstance(parsed, dict):
            return parsed
    elif isinstance(parsed, type(current)):
        return parsed

    raise ValueError(
        f"Override {path!r} expects {type(current).__name__}, "
        f"got {type(parsed).__name__}"
    )


def apply_config_overrides(
    config: Mapping[str, Any], assignments: list[str]
) -> dict[str, Any]:
    """Apply validated dotted-path CLI assignments to a resolved config.

    A backslash escapes a literal dot or backslash in a key, for example
    ``models.qwen3\\.5-4b=...``.
    """
    updated = deepcopy(dict(config))
    for assignment in assignments:
        path, separator, raw_value = assignment.partition("=")
        keys: list[str] = []
        key: list[str] = []
        escaped = False
        for character in path:
            if escaped:
                key.append(character)
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == ".":
                keys.append("".join(key))
                key = []
            else:
                key.append(character)
        if escaped:
            raise ValueError(f"Invalid trailing escape in config override {path!r}")
        keys.append("".join(key))
        if not separator or len(keys) < 2 or any(not key for key in keys):
            raise ValueError(
                f"Invalid override {assignment!r}; expected SECTION.KEY=VALUE"
            )

        cursor: Any = updated
        for depth, key in enumerate(keys):
            if not isinstance(cursor, dict) or key not in cursor:
                options = sorted(cursor) if isinstance(cursor, dict) else []
                raise ValueError(
                    f"Unknown config override path {path!r}: no key {key!r}; "
                    f"possible keys here: {options}"
                )
            if depth < len(keys) - 1:
                cursor = cursor[key]
        leaf = keys[-1]
        cursor[leaf] = _override_value(raw_value, cursor[leaf], path)
    return updated


def repo_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def validate_run_name(name: str) -> str:
    if not RUN_NAME.fullmatch(name):
        raise ValueError(
            "Run name must start with a letter or digit and contain only "
            "letters, digits, '.', '_', or '-'"
        )
    return name


def sglang_port(gpu_id: int) -> int:
    if gpu_id < 0 or gpu_id > 57_535:
        raise ValueError("gpu_id must be between 0 and 57535")
    return 8_000 + gpu_id


def sglang_url(
    config: Mapping[str, Any], inference_gpu_id: int | None = None
) -> str:
    settings = config["inference"]["sglang"]
    active_gpu = (
        config["run"]["inference_gpu"]
        if inference_gpu_id is None
        else inference_gpu_id
    )
    return f"http://{settings['host']}:{sglang_port(active_gpu)}"


def _local_model_is_complete(model_dir: Path) -> bool:
    if not (model_dir / "config.json").is_file():
        return False

    indexes = list(model_dir.glob("*.index.json"))
    if indexes:
        index_complete = False
        for index_path in indexes:
            try:
                index = json.loads(index_path.read_text())
                shards = set(index.get("weight_map", {}).values())
            except (OSError, ValueError, TypeError):
                return False
            index_complete = index_complete or bool(shards) and all(
                (model_dir / shard).is_file() for shard in shards
            )
        return index_complete

    weight_patterns = ("*.safetensors", "pytorch_model*.bin")
    return any(
        next(model_dir.glob(pattern), None) is not None
        for pattern in weight_patterns
    )


def resolve_model_id(config: Mapping[str, Any], model_key: str) -> str:
    try:
        remote_id = config["models"][model_key]
    except KeyError as exc:
        raise ValueError(f"Unknown model key {model_key!r}") from exc

    local_dir = repo_path(config["paths"]["models"]) / model_key
    return str(local_dir) if _local_model_is_complete(local_dir) else remote_id


def rl_config_kwargs(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    run = config["run"]
    optim = config["optim"]
    inference = config["inference"]
    lora = optim["lora"]
    paths = config["paths"]
    values = {
        key: value
        for section in (run, optim, config["logging"], inference)
        for key, value in section.items()
        if not isinstance(value, Mapping)
    }
    for target, source in (
        ("run_name", "name"),
        ("model_key", "model"),
        ("train_gpu_id", "train_gpu"),
        ("inference_gpu_id", "inference_gpu"),
    ):
        values[target] = values.pop(source)

    values.update(
        {
            **{f"lora_{key}": value for key, value in lora.items()},
            "train_data_path": paths["train_data"],
            "run_artifacts_dir": paths["run_artifacts"],
            "system_prompt": config["dataset"]["system_prompt"],
            "execution_limits": ExecutionLimits.from_mapping(config["execution"]),
            "sglang_lora_name": inference["sglang"]["lora_name"],
            "sglang_disable_radix_cache": inference["sglang"].get(
                "disable_radix_cache", False
            ),
        }
    )
    values["sglang_url"] = sglang_url(config, values["inference_gpu_id"])
    values["model_id"] = resolve_model_id(config, values["model_key"])

    # Deferred so setup-time scripts can import config before numpy is installed.
    from .probe_reward import probe_reward_config_from_mapping

    probe = probe_reward_config_from_mapping(config.get("probe", {}))
    if probe.checkpoint:
        probe = replace(probe, checkpoint=str(repo_path(probe.checkpoint)))
    values["probe"] = probe
    diagnostics = config.get("diagnostic_probes", {})
    values["diagnostic_probes"] = tuple(diagnostics.get("probes", []))
    values["diagnostic_grid"] = diagnostics.get("grid", "artifacts/probes/trained_probes")

    if isinstance(values.get("adam_betas"), list):
        values["adam_betas"] = tuple(values["adam_betas"])
    return values
