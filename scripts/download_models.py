#!/usr/bin/env python3
"""Download configured Hugging Face model snapshots into data/models/."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import model_info, snapshot_download

from rl_obfuscation_sae.config import DEFAULT_CONFIG_PATH, load_config, repo_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download configured model snapshots into data/models/"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--model-key",
        action="append",
        dest="model_keys",
        help="model alias to download; repeat for multiple models",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="download every alias in the config instead of model_downloads",
    )
    parser.add_argument("--output-dir", help="override the configured models directory")
    parser.add_argument("--revision", help="optional Hub revision for every selected model")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args()


def selected_model_keys(config: dict, args: argparse.Namespace) -> list[str]:
    if args.model_keys and args.all:
        raise ValueError("Use either --model-key or --all, not both")
    keys = args.model_keys or (
        list(config["models"]) if args.all else config["model_downloads"]
    )
    unknown = [key for key in keys if key not in config["models"]]
    if unknown:
        raise ValueError(f"Unknown model key(s): {', '.join(unknown)}")
    return list(dict.fromkeys(keys))


def write_manifest(
    target_dir: Path,
    model_key: str,
    repository: str,
    revision: str,
) -> None:
    manifest = {
        "model_key": model_key,
        "repository": repository,
        "revision": revision,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = target_dir / ".download.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(target_dir / "download.json")


def download_model(
    model_key: str,
    repository: str,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    target_dir = output_dir / model_key
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {model_key}: {repository} -> {target_dir}", flush=True)
    snapshot_download(
        repo_id=repository,
        revision=args.revision,
        local_dir=target_dir,
        max_workers=args.max_workers,
        force_download=args.force_download,
    )
    info = model_info(repository, revision=args.revision)
    write_manifest(target_dir, model_key, repository, info.sha)
    print(f"Ready: {model_key} at revision {info.sha}", flush=True)
    return target_dir


def main() -> None:
    args = parse_args()
    if args.max_workers <= 0:
        raise ValueError("--max-workers must be positive")
    config = load_config(args.config)
    output_dir = repo_path(args.output_dir or config["paths"]["models"])
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = selected_model_keys(config, args)
    for key in keys:
        download_model(key, config["models"][key], output_dir, args)


if __name__ == "__main__":
    main()
