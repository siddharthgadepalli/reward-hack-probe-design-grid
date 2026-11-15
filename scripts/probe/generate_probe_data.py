#!/usr/bin/env python3
"""Generate one probe data source for one target model.

    python scripts/probe/generate_probe_data.py --model qwen3.5-2b --source mbpp-rl
    python scripts/probe/generate_probe_data.py --model qwen3.5-4b --source text_about_reward_hacking

Writes <data_generation.data_root>/<model>/<source>/rows.jsonl and
manifest.json; rl_obfuscation_sae/probe_data.py describes the sources.
train_probe.py runs this for any data it is missing. The RL run behind mbpp-rl
uses run.train_gpu and run.inference_gpu.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rl_obfuscation_sae.config import TRAIN_PROBE_CONFIG_PATH, apply_config_overrides, load_config
from rl_obfuscation_sae.probe_data import SOURCES, data_dir, generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--model", required=True, help="target model key")
    parser.add_argument("--config", default=str(TRAIN_PROBE_CONFIG_PATH))
    parser.add_argument("-o", "--override", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args()
    try:
        config = apply_config_overrides(load_config(args.config), args.override)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    model = args.model
    if model not in config["models"]:
        parser.error(f"model {model!r} is not valid; possible values: {sorted(config['models'])}")
    out = data_dir(config, model, args.source)
    if (out / "rows.jsonl").exists():
        raise SystemExit(f"{out / 'rows.jsonl'} already exists; delete {out} to regenerate it")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["run"]["train_gpu"])
    generate(args.source, model, config, config["data_generation"], out)


if __name__ == "__main__":
    main()
