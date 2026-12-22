#!/usr/bin/env python3
"""Train every probe configuration in main_configuration and score it on every data source.

    python scripts/probe/train_probe.py
    python scripts/probe/train_probe.py \\
        -o 'main_configuration.target_activation=["residual", "mlp", "attn"]' \\
        -o 'main_configuration.layers=[[3], [19]]' -o 'main_configuration.num_blocks=[1, 16]'

A list in any main_configuration field sweeps it (``layers`` sweeps a list of
layer lists). main_configuration can also be a list of such blocks, for
example to choose layers per model and site; all of them train in one run and
share the output. Missing data sources are generated first (see
generate_probe_data.py). Activations are never saved: for each target model
and site, one forward pass per data source collects the grid's layers in
memory, and every configuration on that site trains from them; configurations
that read the same features train together, sharing every pass over them.
Each configuration trains on its data source's training tasks minus a slice
held out to rank its blocks (by accuracy), and is scored on the validation tasks
of every data source in the grid for the same target model, for every
token_aggregation, probe_training.keep_top fraction of its best blocks (rounded
up) and probe_aggregation. count's block threshold is tuned, per token_aggregation
and keep_top, to maximise accuracy on the held-out slice.

Writes, under probe_training.output_root (artifacts/probes):

    eval_results/<target_model>.csv     one row per configuration, evaluation
                                        source, token aggregation, keep_top and
                                        probe aggregation (replaced by each run)
    trained_probes/<target_model>/config.json
    trained_probes/<target_model>/<data_source>/<config>_lr<lr>/probe.pt, report.json

Use probe.pt as probe.checkpoint in RL. Everything runs on run.train_gpu.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rl_obfuscation_sae.activations import collect_activations, model_layout
from rl_obfuscation_sae.config import (
    TRAIN_PROBE_CONFIG_PATH, apply_config_overrides, load_config, repo_path, resolve_model_id,
)
from rl_obfuscation_sae.probe_data import SOURCES, data_dir, generate, is_val_task, load_rows
from rl_obfuscation_sae.probing import (
    BlockProbe, accuracy, aggregate, balanced_accuracy, block_slices, count_threshold, expand_grid, predict_blocks,
    save_probe, spec_meta, top_blocks, train_block_probes,
)


def parse_config() -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(TRAIN_PROBE_CONFIG_PATH))
    parser.add_argument("-o", "--override", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args()
    try:
        return apply_config_overrides(load_config(args.config), args.override)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def split(rows: list[dict], settings: dict, seed_offset: int = 0) -> np.ndarray:
    return np.array([is_val_task(row["task_id"], settings["val_fraction"], settings["seed"] + seed_offset)
                     for row in rows])


def ensure_data(config: dict, specs) -> None:
    """Generate every data source the grid reads that does not exist yet."""
    for model, source in sorted({(spec.target_model, spec.data_source) for spec in specs}):
        if not (data_dir(config, model, source) / "rows.jsonl").exists():
            generate(source, model, config, config["data_generation"], data_dir(config, model, source))


def load_source(config: dict, model: str, source: str, settings: dict) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """(rows, labels, validation mask), failing loudly if a split lacks a class."""
    rows = load_rows(data_dir(config, model, source))
    labels = np.array([row["cls"] == "hack" for row in rows], dtype=np.int64)
    val = split(rows, settings)
    for name, mask in (("training", ~val), ("validation", val)):
        counts = np.bincount(labels[mask], minlength=2)
        if counts.min() == 0:
            raise SystemExit(f"{model}/{source}: the {name} tasks have {counts[1]} hack and {counts[0]} honest "
                             f"rows; probes need both (see {data_dir(config, model, source)}/manifest.json)")
    return rows, labels, val


def write_results(out: Path, results: list[dict]) -> None:
    """One CSV per target model in ``out``."""
    for model in sorted({row["target_model"] for row in results}):
        rows = [row for row in results if row["target_model"] == model]
        with (out / f"{model}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def train_group(specs, config, layouts, sources, activations, aggregations, token_aggregations, out,
                device) -> list[dict]:
    """Train probes that read the same features (one model, source, site and layer set)
    together, rank each one's blocks on a held-out slice of the training tasks, score
    every token aggregation, keep_top fraction and probe aggregation on every source's
    validation rows, save them.
    A list of learning rates trains every configuration once per rate."""
    settings = config["probe_training"]
    lrs = settings["lr"] if isinstance(settings["lr"], list) else [settings["lr"]]
    specs = [(spec, lr) for spec in specs for lr in lrs]
    first = specs[0][0]
    rows, labels, val = sources[(first.target_model, first.data_source)]
    collected, offsets = activations[first.data_source]
    arrays = [collected[(first.target_activation, layer)] for layer in first.layers]
    layout = layouts[first.target_model][first.target_activation]
    width = sum(layout[layer][0] for layer in first.layers)
    probes = [BlockProbe(block_slices(layout, spec.layers, spec.num_blocks), width, spec.probe_architecture,
                         spec.token_pooling, settings["mlp_hidden"]).to(device) for spec, _ in specs]
    train_rows = np.flatnonzero(~val)
    select = split([rows[i] for i in train_rows], settings, seed_offset=1)
    fit_rows, select_rows = train_rows[~select], train_rows[select]
    train_block_probes(probes, arrays, offsets, labels, fit_rows, settings, [lr for _, lr in specs])
    token_methods = sorted(set(token_aggregations) | {"mean"})
    selection_scores = predict_blocks(probes, arrays, offsets, select_rows, settings["batch_tokens"], token_methods)
    selection = [[accuracy(labels[select_rows], scores["mean"][:, b]) for b in range(scores["mean"].shape[1])]
                 for scores in selection_scores]
    thresholds = [{token: {f"{fraction:g}": count_threshold(scores[token][:, top_blocks(ranking, fraction)],
                                                            labels[select_rows])
                           for fraction in settings["keep_top"]} for token in token_methods}
                  for scores, ranking in zip(selection_scores, selection)]
    print(f"{first.target_model}/{first.data_source}/{first.target_activation}_L{'-'.join(map(str, first.layers))}: "
          f"trained {len(probes)} probes on {fit_rows.size} rows, ranked blocks on {select_rows.size}", flush=True)

    results = []
    reports = [{**spec_meta(spec), "lr": lr, "fit_rows": int(fit_rows.size), "selection_rows": int(select_rows.size),
                "selection_block_accuracy": selection[i]} for i, (spec, lr) in enumerate(specs)]
    for source, (eval_collected, eval_offsets) in activations.items():
        _, eval_labels, eval_val = sources[(first.target_model, source)]
        eval_arrays = [eval_collected[(first.target_activation, layer)] for layer in first.layers]
        index = np.flatnonzero(eval_val)
        truth = eval_labels[index]
        predictions = predict_blocks(probes, eval_arrays, eval_offsets, index, settings["batch_tokens"], token_methods)
        for (spec, lr), report, ranking, threshold, scores in zip(specs, reports, selection, thresholds, predictions):
            if source == spec.data_source:
                report["validation_block_accuracy"] = [accuracy(truth, scores["mean"][:, b])
                                                       for b in range(spec.num_blocks)]
            for token_method, fraction, method in itertools.product(token_aggregations, settings["keep_top"],
                                                                    aggregations):
                kept = top_blocks(ranking, fraction)
                combined = aggregate(scores[token_method], kept, method, threshold[token_method][f"{fraction:g}"])
                results.append({
                    **spec_meta(spec), "layers": "-".join(map(str, spec.layers)), "config": spec.name,
                    "lr": lr, "keep_top": fraction, "kept_blocks": int(kept.sum()), "eval_source": source,
                    "token_aggregation": token_method, "probe_aggregation": method,
                    "accuracy": accuracy(truth, combined), "balanced_accuracy": balanced_accuracy(truth, combined > 0.5),
                    "rows": int(index.size), "hacks": int(truth.sum()),
                })
    for (spec, lr), probe, report, ranking, threshold in zip(specs, probes, reports, selection, thresholds):
        target = out / spec.target_model / spec.data_source / f"{spec.name}_lr{lr:g}"
        target.mkdir(parents=True, exist_ok=True)
        save_probe(target / "probe.pt", probe, {**spec_meta(spec), "lr": lr, "selection_accuracy": ranking,
                                                "count_thresholds": threshold})
        (target / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return results


def main() -> None:
    config = parse_config()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["run"]["train_gpu"])
    # Imported only now: it touches CUDA, which fixes the visible devices.
    from rl_obfuscation_sae.training import load_model_and_tokenizer
    settings = config["probe_training"]
    blocks = config["main_configuration"]
    blocks = blocks if isinstance(blocks, list) else [blocks]
    as_list = lambda value: value if isinstance(value, list) else [value]  # noqa: E731
    candidates = {model for block in blocks for model in as_list(block.get("target_model"))}
    layouts = {model: model_layout(resolve_model_id(config, model)) for model in candidates if model in config["models"]}
    specs, aggregations, token_aggregations, errors = [], [], [], []
    for number, block in enumerate(blocks):
        try:
            block_specs, block_aggregations, block_token_aggregations = expand_grid(
                block, sorted(config["models"]), SOURCES, layouts)
        except ValueError as exc:
            errors.append(f"main_configuration[{number}]: {exc}" if len(blocks) > 1 else str(exc))
            continue
        specs += [spec for spec in block_specs if spec not in specs]
        aggregations += [method for method in block_aggregations if method not in aggregations]
        token_aggregations += [method for method in block_token_aggregations if method not in token_aggregations]
    if errors:
        raise SystemExit("\n".join(errors))
    root = repo_path(settings["output_root"])
    out, results_dir = root / "trained_probes", root / "eval_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    for model_key in sorted({spec.target_model for spec in specs}):
        (out / model_key).mkdir(parents=True, exist_ok=True)
        (out / model_key / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{len(specs)} probe configurations x {len(token_aggregations)} token aggregations x "
          f"{len(aggregations)} probe aggregations -> {root}", flush=True)

    ensure_data(config, specs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = sorted({(spec.target_model, spec.data_source) for spec in specs})
    sources = {key: load_source(config, *key, settings) for key in keys}

    results = []
    for model_key in sorted({spec.target_model for spec in specs}):
        model, tokenizer = load_model_and_tokenizer(resolve_model_id(config, model_key), trust_remote_code=False)
        for site in sorted({spec.target_activation for spec in specs if spec.target_model == model_key}):
            group = [spec for spec in specs if (spec.target_model, spec.target_activation) == (model_key, site)]
            pairs = [(site, layer) for layer in sorted({layer for spec in group for layer in spec.layers})]
            print(f"[activations] {model_key}: {pairs}", flush=True)
            activations = {
                source: collect_activations(model, sources[(m, source)][0], pairs,
                                            pad_token_id=tokenizer.pad_token_id,
                                            batch_size=settings["forward_batch_size"])
                for m, source in keys if m == model_key
            }
            feature_sets = {}
            for spec in group:
                feature_sets.setdefault((spec.data_source, spec.layers), []).append(spec)
            for same_features in feature_sets.values():
                results += train_group(same_features, config, layouts, sources, activations, aggregations,
                                       token_aggregations, out, device)
                write_results(results_dir, results)
            del activations
        del model
        torch.cuda.empty_cache()

    print(f"Wrote {len(results)} result rows to {results_dir}", flush=True)


if __name__ == "__main__":
    main()
