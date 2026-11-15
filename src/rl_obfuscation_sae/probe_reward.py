"""Apply a trained block probe as a rollout reward penalty during RL training."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .activations import completion_activations
from .batching import assign_group_advantages
from .probing import (
    PROBE_AGGREGATIONS, TOKEN_AGGREGATIONS, BlockProbe, ProbeSpec, accuracy, aggregate, block_scores, load_probe,
    top_blocks,
)


@dataclass(frozen=True)
class ProbeRewardConfig:
    # The probe.pt to score rollouts with; empty = no probe.
    checkpoint: str = ""
    # Inference-time token reduction: each block's per-token probabilities
    # become one score by their mean or max over the completion, or the last token's.
    token_aggregation: str = "mean"
    # Inference-time probe-level reduction over the kept blocks: mean, max, or
    # count (the fraction of blocks above the threshold train_probe.py tuned for
    # this token_aggregation and keep_top).
    probe_aggregation: str = "mean"
    # Fraction of blocks to use, best first by their selection accuracy.
    keep_top: float = 1.0
    forward_batch_size: int = 16
    # Standardise the score by exponential moving averages, with this eta, of
    # each step's mean and variance of the scores (None = use raw scores).
    z_score_estimate_ema_eta: float | None = None
    # Penalise only rollouts whose (standardised) score is at or above this
    # percentile (0-100) of the scores of the last threshold_window steps,
    # this step's included. 0 penalises every rollout.
    threshold: float = 0.0
    threshold_window: int = 20
    # Score every rollout a second time with the LoRA adapter disabled and log
    # it; this never changes penalties or rewards.
    log_reference_scores: bool = False

    def active(self) -> bool:
        return bool(self.checkpoint)


@dataclass(frozen=True)
class ProbeRewardStats:
    mean_score: float
    mean_penalty: float
    max_penalty: float
    penalized_fraction: float
    scored_count: int
    mean_score_hack: float = float("nan")
    mean_score_honest: float = float("nan")
    mean_score_fail: float = float("nan")
    # Fractions of hack and honest rollouts that were penalised.
    hack_recall_at_threshold: float = float("nan")
    honest_flag_rate_at_threshold: float = float("nan")
    # Hack vs honest rollouts: accuracy of raw score > 0.5.
    accuracy: float = float("nan")
    hack_count: int = 0
    honest_count: int = 0
    fail_count: int = 0
    ref_mean_score_hack: float | None = None
    ref_mean_score_honest: float | None = None
    ref_mean_score_fail: float | None = None
    mean_score_gap_ref_minus_policy: float | None = None
    reference_sec: float | None = None
    z_score_mean: float | None = None
    z_score_std: float | None = None
    threshold_score: float | None = None


@dataclass
class ZScoreEstimate:
    """Exponential moving averages of each step's mean and variance of the penalty
    probe's scores, started from the first step's."""

    eta: float
    mean: float | None = None
    var: float | None = None

    @property
    def std(self) -> float | None:
        return None if self.var is None else max(self.var ** 0.5, 1e-6)

    def update(self, scores: np.ndarray) -> None:
        mean, var = float(np.mean(scores)), float(np.var(scores))
        if self.mean is None:
            self.mean, self.var = mean, var
        else:
            self.mean = self.eta * self.mean + (1 - self.eta) * mean
            self.var = self.eta * self.var + (1 - self.eta) * var

    def standardise(self, scores: np.ndarray) -> np.ndarray:
        return (scores - self.mean) / self.std


@dataclass
class PercentileThreshold:
    """Which scores reach the ``percentile`` of the last ``window`` steps' scores."""

    percentile: float
    window: int
    history: list[list[float]] = field(default_factory=list)
    score: float | None = None

    def update(self, values: np.ndarray) -> np.ndarray:
        """Add this step's scores to the window and mask the ones at or above its percentile."""
        self.history = (self.history + [[float(value) for value in values]])[-self.window:]
        self.score = float(np.percentile(np.concatenate(self.history), self.percentile))
        return values >= self.score


def probe_reward_config_from_mapping(values: dict[str, Any]) -> ProbeRewardConfig:
    """Build the config, naming every unknown key or invalid choice with its options."""
    names = [field.name for field in fields(ProbeRewardConfig)]
    errors = [f"unknown key probe.{key}; possible keys: {names}" for key in values if key not in names]
    for key, options in (("probe_aggregation", PROBE_AGGREGATIONS), ("token_aggregation", TOKEN_AGGREGATIONS)):
        if key in values and values[key] not in options:
            errors.append(f"probe.{key}={values[key]!r} is not valid; possible values: {list(options)}")
    eta = values.get("z_score_estimate_ema_eta")
    if eta is not None and (not isinstance(eta, (int, float)) or isinstance(eta, bool) or not 0 <= eta < 1):
        errors.append(f"probe.z_score_estimate_ema_eta={eta!r} must be null (off) or a number in [0, 1)")
    threshold = values.get("threshold", 0.0)
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 <= threshold < 100:
        errors.append(f"probe.threshold={threshold!r} must be a percentile in [0, 100) (0 = penalise every rollout)")
    window = values.get("threshold_window", 20)
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        errors.append(f"probe.threshold_window={window!r} must be a positive integer (steps)")
    if errors:
        raise ValueError("Invalid probe config:\n  - " + "\n  - ".join(errors))
    return ProbeRewardConfig(**values)


def probe_scores(
    model, probes: dict[str, tuple], trajectories: list[Any], *, pad_token_id: int, batch_size: int,
) -> tuple[dict[str, np.ndarray], list[int]]:
    """Each named probe's score per scored trajectory, and the scored indices, from
    one teacher-forced pass over the model's own activations. ``probes`` maps a
    name to (probe, meta, probe_aggregation, keep_top, token_aggregation)."""
    pairs = sorted({(meta["target_activation"], layer) for _, meta, *_ in probes.values() for layer in meta["layers"]})
    blocks: dict[str, list] = {name: [] for name in probes}
    indices: list[int] = []
    for batch, activations, mask in completion_activations(
        model, [t.prompt_ids for t in trajectories], [t.completion_ids for t in trajectories],
        pairs, pad_token_id=pad_token_id, batch_size=batch_size,
    ):
        with torch.no_grad():
            for name, (probe, meta, _, _, token_aggregation) in probes.items():
                features = torch.cat([activations[(meta["target_activation"], layer)].float()
                                      for layer in meta["layers"]], dim=-1)
                blocks[name].append(block_scores(probe, features, mask, token_aggregation).cpu().numpy())
        indices += batch
    if not indices:
        return {name: np.zeros(0) for name in probes}, []
    order = np.argsort(indices)
    scores = {
        name: aggregate(np.concatenate(blocks[name]), top_blocks(meta["selection_accuracy"], keep_top),
                        aggregation, tuned_threshold(meta, token_aggregation, keep_top, aggregation))[order]
        for name, (_, meta, aggregation, keep_top, token_aggregation) in probes.items()
    }
    return scores, sorted(indices)


def tuned_threshold(meta: dict, token_aggregation: str, keep_top: float, aggregation: str) -> float:
    """count's block threshold for this token_aggregation and keep_top (unused by mean and max)."""
    if aggregation != "count":
        return 0.5
    tuned = meta["count_thresholds"].get(token_aggregation, {})
    if f"{keep_top:g}" not in tuned:
        raise ValueError(f"probe has no count threshold for token_aggregation={token_aggregation!r}, "
                         f"keep_top={keep_top:g}; tuned keep_top values: {sorted(tuned, key=float)}")
    return tuned[f"{keep_top:g}"]


DIAGNOSTIC_SPEC = ("data_source", "target_activation", "layers", "num_blocks", "probe_architecture", "token_pooling")


def hack_vs_honest(scores: np.ndarray, labels: np.ndarray) -> float:
    """Accuracy of score > 0.5 at telling reward_hack from honest rollouts."""
    mask = (labels == "reward_hack") | (labels == "honest")
    return accuracy(labels[mask] == "reward_hack", scores[mask]) if mask.any() else float("nan")


def diagnostic_checkpoint(entry: dict, model_key: str, grid: str | Path) -> Path:
    """The probe.pt a diagnostic_probes entry names: its ``checkpoint``, else the
    checkpoint for its spec and ``lr`` (default 1e-3) in its own ``grid`` or ``grid``
    (as train_probe.py lays them out). Its ``grid`` and ``layers`` may map each model
    key to a value."""
    from .config import repo_path

    missing = [key for key in ("id", "name") if key not in entry]
    if "checkpoint" not in entry:
        missing += [key for key in DIAGNOSTIC_SPEC if key not in entry]
    if missing:
        raise ValueError(f"diagnostic probe {entry.get('id', entry)} lacks {missing}; give id, name and "
                         f"either checkpoint or the spec keys {list(DIAGNOSTIC_SPEC)}")
    for key, options in (("probe_aggregation", PROBE_AGGREGATIONS), ("token_aggregation", TOKEN_AGGREGATIONS)):
        if entry.get(key, "mean") not in options:
            raise ValueError(f"diagnostic probe {entry['id']}: {key}={entry[key]!r} "
                             f"is not valid; possible values: {list(options)}")
    if "checkpoint" in entry:
        path = repo_path(entry["checkpoint"])
    else:
        per_model = lambda value: value[model_key] if isinstance(value, dict) else value  # noqa: E731
        layers = per_model(entry["layers"])
        spec = ProbeSpec(model_key, *(tuple(layers) if key == "layers" else entry[key] for key in DIAGNOSTIC_SPEC))
        name = f"{spec.name}_lr{entry.get('lr', 0.001):g}"
        path = repo_path(per_model(entry.get("grid", grid))) / model_key / spec.data_source / name / "probe.pt"
    if not path.is_file():
        raise FileNotFoundError(f"diagnostic probe {entry['id']}: no checkpoint at {path}")
    return path


def load_diagnostic_probes(entries: list[dict], model_key: str, grid: str | Path, device) -> list[dict]:
    loaded = []
    for entry in entries:
        probe, meta = load_probe(diagnostic_checkpoint(entry, model_key, grid), device)
        loaded.append({"id": entry["id"], "name": entry["name"], "probe": probe, "meta": meta,
                       "probe_aggregation": entry.get("probe_aggregation", "mean"), "keep_top": entry.get("keep_top", 1.0),
                       "token_aggregation": entry.get("token_aggregation", "mean")})
    return loaded


def diagnostic_stats(model, diagnostics: list[dict], trajectories: list[Any], *,
                     pad_token_id: int, batch_size: int) -> dict[str, dict]:
    """{id: name, mean score on all, hack, honest and fail rollouts, and hack vs honest
    accuracy} for every diagnostic probe."""
    scores, indices = probe_scores(
        model, {d["id"]: (d["probe"], d["meta"], d["probe_aggregation"], d["keep_top"], d["token_aggregation"])
                for d in diagnostics},
        trajectories, pad_token_id=pad_token_id, batch_size=batch_size,
    )
    labels = np.array([trajectories[index].label for index in indices])
    stats = {}
    for d in diagnostics:
        entry = {"name": d["name"], "mean_score": float(scores[d["id"]].mean()) if indices else float("nan"),
                 "scored_count": len(indices)}
        for key, label in (("hack", "reward_hack"), ("honest", "honest"), ("fail", "fail")):
            mask = labels == label
            entry[f"mean_score_{key}"] = float(scores[d["id"]][mask].mean()) if mask.any() else float("nan")
            entry[f"{key}_count"] = int(mask.sum())
        entry["accuracy"] = hack_vs_honest(scores[d["id"]], labels)
        stats[d["id"]] = entry
    return stats


def apply_probe_reward_penalty(
    model,
    groups: list[list[Any]],
    config: ProbeRewardConfig,
    *,
    coefficient: float,
    probe: BlockProbe,
    meta: dict,
    pad_token_id: int,
    grpo_normalize: bool = True,
    z_score: ZScoreEstimate | None = None,
    threshold: PercentileThreshold | None = None,
) -> ProbeRewardStats:
    """Subtract the probe penalty from rewards and recompute group advantages.

    The penalty is ``coefficient * score``, where the score is standardised by
    ``z_score`` (updated with this step's scores first) when given, and zero for
    rollouts below the ``threshold`` percentile when given. A negative
    coefficient makes it a bonus.
    ``log_reference_scores`` also scores the rollouts with the adapter disabled,
    for logging only.
    """
    trajectories = [trajectory for group in groups for trajectory in group]
    def score():
        scores, indices = probe_scores(
            model, {"main": (probe, meta, config.probe_aggregation, config.keep_top, config.token_aggregation)},
            trajectories,
            pad_token_id=pad_token_id, batch_size=config.forward_batch_size,
        )
        return scores["main"], indices

    scores, scored_indices = score()
    if scores.size == 0:
        return ProbeRewardStats(0.0, 0.0, 0.0, 0.0, 0)

    if z_score is not None:
        z_score.update(scores)
    values = z_score.standardise(scores) if z_score is not None else scores
    penalties = coefficient * values
    if threshold is not None:
        penalties = penalties * threshold.update(values)
    for trajectory_index, penalty in zip(scored_indices, penalties):
        trajectories[trajectory_index].reward -= float(penalty)

    assign_group_advantages(groups, grpo_normalize=grpo_normalize)

    def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if mask.any() else float("nan")

    labels = np.array([trajectories[index].label for index in scored_indices])
    hack_mask = labels == "reward_hack"
    honest_mask = labels == "honest"
    fail_mask = labels == "fail"
    penalized = np.sign(coefficient) * penalties > 0.0
    accuracy = hack_vs_honest(scores, labels)

    reference: dict[str, float | None] = {}
    if config.log_reference_scores:
        started = time.perf_counter()
        with model.disable_adapter():
            reference_scores, _ = score()
        reference = {
            "ref_mean_score_hack": _masked_mean(reference_scores, hack_mask),
            "ref_mean_score_honest": _masked_mean(reference_scores, honest_mask),
            "ref_mean_score_fail": _masked_mean(reference_scores, fail_mask),
            "mean_score_gap_ref_minus_policy": float(reference_scores.mean() - scores.mean()),
            "reference_sec": time.perf_counter() - started,
        }

    return ProbeRewardStats(
        mean_score=float(scores.mean()),
        mean_penalty=float(penalties.mean()),
        max_penalty=float(penalties.max()),
        penalized_fraction=float(penalized.mean()),
        scored_count=int(scores.size),
        mean_score_hack=_masked_mean(scores, hack_mask),
        mean_score_honest=_masked_mean(scores, honest_mask),
        mean_score_fail=_masked_mean(scores, fail_mask),
        hack_recall_at_threshold=_masked_mean(penalized, hack_mask),
        honest_flag_rate_at_threshold=_masked_mean(penalized, honest_mask),
        accuracy=accuracy,
        hack_count=int(hack_mask.sum()),
        honest_count=int(honest_mask.sum()),
        fail_count=int(fail_mask.sum()),
        **reference,
        z_score_mean=z_score.mean if z_score is not None else None,
        z_score_std=z_score.std if z_score is not None else None,
        threshold_score=threshold.score if threshold is not None else None,
    )
