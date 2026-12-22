"""Block probes over one activation site: training, scoring and metrics.

A probe configuration reads one site (see :mod:`.activations`) at one or more
layers, concatenates the layers, and splits the result into ``num_blocks``
equal groups of units (dimensions, or attention heads for ``attn``). Each
block gets its own small probe, all trained in parallel, and every completion
token is a training sample labelled with its completion's class. ``token_pooling``:

    single  the probe reads the token's own activation
    attn    the probe reads a causal softmax-weighted mean of the block's
            activations over the completion so far, weighted by a learned query

At test time ``token_aggregation`` turns a block's per-token probabilities into
one score per completion (mean or max over the completion, or the last
token), and ``probe_aggregation`` combines the top fraction of blocks, ranked
by their accuracy (with mean token aggregation) on a slice of the training tasks held
out from fitting. count's block threshold is tuned on the same slice.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .activations import SITES, feature_batch

ARCHITECTURES = ("linear", "mlp")
TOKEN_POOLINGS = ("single", "attn")
PROBE_AGGREGATIONS = ("mean", "max", "count")
TOKEN_AGGREGATIONS = ("mean", "max", "last")
GRID_KEYS = (
    "target_model", "data_source", "target_activation", "layers", "num_blocks",
    "probe_architecture", "token_pooling", "probe_aggregation", "token_aggregation",
)


@dataclass(frozen=True)
class ProbeSpec:
    """One trainable configuration; every token_aggregation and probe_aggregation is evaluated on it."""

    target_model: str
    data_source: str
    target_activation: str
    layers: tuple[int, ...]
    num_blocks: int
    probe_architecture: str
    token_pooling: str

    @property
    def name(self) -> str:
        layers = "-".join(map(str, self.layers))
        return (f"{self.target_activation}_L{layers}_b{self.num_blocks}_"
                f"{self.probe_architecture}_{self.token_pooling}")


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def expand_grid(
    main: dict, models: Sequence[str], sources: Sequence[str], layouts: dict
) -> tuple[list[ProbeSpec], list[str], list[str]]:
    """Every combination in ``main_configuration`` (a list in any field sweeps it),
    and the probe_aggregation and token_aggregation values to evaluate.

    ``layers`` is a list of layers, or a list of such lists to sweep.
    ``layouts`` maps each target model to :func:`activations.model_layout`.
    Raises ValueError listing every incompatible value with the possible ones.
    """
    errors = [f"unknown key {key!r}; possible keys: {list(GRID_KEYS)}" for key in main if key not in GRID_KEYS]
    errors += [f"missing key {key!r}" for key in GRID_KEYS if key not in main]
    if errors:
        raise ValueError("Invalid main_configuration:\n  - " + "\n  - ".join(errors))

    def options(key):
        value = main[key]
        if key == "layers":
            return [value] if all(isinstance(v, int) for v in value) else value
        return value if isinstance(value, list) else [value]

    choices = {
        "target_model": list(models), "data_source": list(sources), "target_activation": list(SITES),
        "probe_architecture": list(ARCHITECTURES), "token_pooling": list(TOKEN_POOLINGS),
        "probe_aggregation": list(PROBE_AGGREGATIONS), "token_aggregation": list(TOKEN_AGGREGATIONS),
    }
    for key, allowed in choices.items():
        errors += [f"{key}={value!r} is not valid; possible values: {allowed}"
                   for value in options(key) if value not in allowed]
    for layers in options("layers"):
        if not layers or not all(isinstance(v, int) and not isinstance(v, bool) for v in layers):
            errors.append(f"layers={layers!r} must be a non-empty list of layer indices")
    for blocks in options("num_blocks"):
        if not isinstance(blocks, int) or isinstance(blocks, bool) or blocks < 1:
            errors.append(f"num_blocks={blocks!r} must be a positive integer")
    if errors:
        raise ValueError("Invalid main_configuration:\n  - " + "\n  - ".join(errors))

    specs = []
    for model, source, site, layers, blocks, arch, token in itertools.product(
        options("target_model"), options("data_source"), options("target_activation"),
        options("layers"), options("num_blocks"), options("probe_architecture"),
        options("token_pooling"),
    ):
        layout = layouts[model][site]
        missing = [layer for layer in layers if layer not in layout]
        if missing:
            errors.append(f"layers={layers} has no {site!r} site at layer(s) {missing} in {model}; "
                          f"possible layers: {sorted(layout)}")
            continue
        units = sum(layout[layer][1] for layer in layers)
        if units % blocks:
            unit = "attention heads" if site == "attn" else "dimensions"
            errors.append(f"num_blocks={blocks} does not split the {units} {unit} of {site} at layers "
                          f"{layers} in {model} equally; possible values: {_divisors(units)}")
            continue
        specs.append(ProbeSpec(model, source, site, tuple(layers), blocks, arch, token))
    if errors:
        raise ValueError("Invalid main_configuration:\n  - " + "\n  - ".join(dict.fromkeys(errors)))
    return list(dict.fromkeys(specs)), options("probe_aggregation"), options("token_aggregation")


def block_slices(layout: dict[int, tuple[int, int]], layers: Sequence[int], num_blocks: int) -> list[tuple[int, int]]:
    """(start, end) feature ranges of ``num_blocks`` equal groups of consecutive units."""
    unit_ends = []
    offset = 0
    for layer in layers:
        width, units = layout[layer]
        unit_ends += [offset + (index + 1) * (width // units) for index in range(units)]
        offset += width
    per_block = len(unit_ends) // num_blocks
    starts = [0] + unit_ends[per_block - 1 :: per_block][:-1]
    return list(zip(starts, unit_ends[per_block - 1 :: per_block]))


class BlockProbe(nn.Module):
    """One linear or one-hidden-layer probe per block, run in parallel.

    Features are standardised with the training tokens' mean and std, then
    split into blocks: a reshape when the blocks are equal consecutive slices,
    otherwise a gather into a common width (shorter blocks are zero-padded).
    ``forward`` returns per-token logits [rows, tokens, blocks].
    """

    def __init__(self, blocks: list[tuple[int, int]], width: int, architecture: str,
                 token_pooling: str, hidden: int) -> None:
        super().__init__()
        self.config = {"blocks": [list(b) for b in blocks], "width": width, "architecture": architecture,
                       "token_pooling": token_pooling, "hidden": hidden}
        block_width = max(end - start for start, end in blocks)
        index = torch.full((len(blocks), block_width), width)
        for row, (start, end) in enumerate(blocks):
            index[row, : end - start] = torch.arange(start, end)
        self.register_buffer("index", index)
        self.contiguous = index.numel() == width and bool((index.flatten() == torch.arange(width)).all())
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        n = len(blocks)
        self.query = nn.Parameter(torch.zeros(n, block_width)) if token_pooling == "attn" else None
        if architecture == "linear":
            self.weight = nn.Parameter(torch.zeros(n, block_width))
        else:
            self.hidden_weight = nn.Parameter(torch.randn(n, block_width, hidden) / block_width ** 0.5)
            self.hidden_bias = nn.Parameter(torch.zeros(n, hidden))
            self.weight = nn.Parameter(torch.zeros(n, hidden))
        self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = (features - self.mean) / self.std
        rows, tokens = x.shape[:2]
        if self.contiguous:
            x = x.view(rows, tokens, *self.index.shape)  # [N, T, B, W]
        else:
            x = torch.cat([x, x.new_zeros(rows, tokens, 1)], dim=-1)[..., self.index]
        weights = None
        if self.query is not None:
            scores = torch.einsum("ntbw,bw->nbt", x, self.query)
            causal = torch.ones(tokens, tokens, dtype=torch.bool, device=mask.device).tril()
            allowed = causal & mask[:, None, None, :]  # [N, 1, query, key]
            weights = scores[:, :, None, :].masked_fill(~allowed, float("-inf")).softmax(dim=-1)
        if self.config["architecture"] == "mlp":
            if weights is not None:
                x = torch.einsum("nbqk,nkbw->nqbw", weights, x)
            x = F.gelu(torch.einsum("ntbw,bwh->ntbh", x, self.hidden_weight) + self.hidden_bias)
            return torch.einsum("ntbh,bh->ntb", x, self.weight) + self.bias
        logits = torch.einsum("ntbw,bw->ntb", x, self.weight)
        if weights is not None:
            # Pooling commutes with a linear head, so pool the per-token logits.
            logits = torch.einsum("nbqk,nkb->nqb", weights, logits)
        return logits + self.bias


def aggregate_tokens(probabilities: torch.Tensor, mask: torch.Tensor, token_aggregation: str) -> torch.Tensor:
    """Per-token probabilities [rows, tokens, blocks] to one score per completion and
    block [rows, blocks]: their mean or max over the completion, or the last token's."""
    if token_aggregation == "mean":
        return (probabilities * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True)
    if token_aggregation == "max":
        return probabilities.masked_fill(~mask[..., None], 0.0).amax(dim=1)
    last = (mask * torch.arange(mask.shape[1], device=mask.device)).argmax(dim=1)
    return probabilities[torch.arange(mask.shape[0], device=mask.device), last]


def block_scores(probe: BlockProbe, features: torch.Tensor, mask: torch.Tensor,
                 token_aggregation: str = "mean") -> torch.Tensor:
    """Each block's completion score [rows, blocks] (see :func:`aggregate_tokens`)."""
    return aggregate_tokens(probe(features, mask).sigmoid(), mask, token_aggregation)


def aggregate(scores: np.ndarray, kept: np.ndarray, method: str, count_threshold: float) -> np.ndarray:
    """Combine the kept blocks' scores [rows, blocks] into one score per row in [0, 1].

    mean and max are over blocks; count is the fraction of blocks above ``count_threshold``
    (see :func:`count_threshold`).
    """
    scores = scores[:, kept]
    if method == "mean":
        return scores.mean(1)
    if method == "max":
        return scores.max(1)
    return (scores > count_threshold).mean(1)


def count_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The block threshold that maximises count's accuracy on these rows' kept block
    scores [rows, blocks] (ties: the one nearest 0.5).

    count calls a row a hack when more than half its blocks score above the
    threshold, that is when its (blocks // 2 + 1)-th highest block score does.
    """
    k = scores.shape[1]
    pivot = np.sort(scores, axis=1)[:, k - k // 2 - 1]
    order = np.argsort(pivot, kind="stable")
    pivot, hack = pivot[order], np.asarray(labels).astype(bool)[order]
    # Cut i lies between pivot[i - 1] and pivot[i]: the first i rows are called honest.
    cuts = np.concatenate([[pivot[0] - 1e-3], (pivot[:-1] + pivot[1:]) / 2, [pivot[-1] + 1e-3]])
    correct = np.concatenate([[0], np.cumsum(~hack)]) + np.concatenate([np.cumsum(hack[::-1])[::-1], [0]])
    correct[1:-1][pivot[:-1] == pivot[1:]] = -1  # no cut between equal scores
    best = np.flatnonzero(correct == correct.max())
    return float(cuts[best[np.argmin(np.abs(cuts[best] - 0.5))]])


def token_batches(rows: Sequence[int], lengths: np.ndarray, budget: int, rng=None) -> list[list[int]]:
    """Consecutive groups of ``rows`` (shuffled when ``rng`` is given) whose padded
    size, rows times the longest ``lengths[row]``, stays within ``budget`` tokens."""
    batches, current, longest = [], [], 0
    for row in (rng.permutation(rows) if rng is not None else rows):
        if current and (len(current) + 1) * max(longest, lengths[row]) > budget:
            batches.append(current)
            current, longest = [], 0
        current.append(row)
        longest = max(longest, lengths[row])
    return batches + [current] if current else batches


@torch.no_grad()
def predict_blocks(probes: Sequence[BlockProbe], arrays, offsets, rows: Sequence[int], batch_tokens: int,
                   token_aggregations: Sequence[str] = ("mean",)) -> list[dict[str, np.ndarray]]:
    """Each probe's block scores [len(rows), blocks] per token aggregation, from one pass
    over the rows' activations."""
    for probe in probes:
        probe.eval()
    rows = np.asarray(rows)
    lengths = np.diff(offsets)[rows]
    out = [{method: np.zeros((len(rows), len(probe.config["blocks"]))) for method in token_aggregations}
           for probe in probes]
    for batch in token_batches(np.argsort(lengths, kind="stable"), lengths, batch_tokens):
        features, mask = feature_batch(arrays, offsets, rows[batch], probes[0].mean.device)
        for probe, scores in zip(probes, out):
            probabilities = probe(features, mask).sigmoid()
            for method in token_aggregations:
                scores[method][batch] = aggregate_tokens(probabilities, mask, method).cpu().numpy()
    return out


def train_block_probes(
    probes: Sequence[BlockProbe],
    arrays,
    offsets: np.ndarray,
    labels: np.ndarray,
    rows: np.ndarray,
    settings: dict,
    lrs: Sequence[float] | None = None,
) -> None:
    """Fit probes that read the same features on every completion token of ``rows``
    (class-balanced BCE, one AdamW each, at ``lrs[i]`` or settings["lr"]), sharing
    every pass over the activations."""
    device = probes[0].mean.device
    lengths = np.diff(offsets)
    total = torch.zeros(probes[0].mean.numel(), dtype=torch.float64, device=device)
    squares = torch.zeros_like(total)
    count = 0
    for batch in token_batches(rows, lengths, settings["batch_tokens"]):
        features, mask = feature_batch(arrays, offsets, batch, device)
        tokens = features[mask].double()
        total += tokens.sum(0)
        squares += (tokens ** 2).sum(0)
        count += tokens.shape[0]
    mean = total / count
    std = (squares / count - mean ** 2).clamp_min(0).sqrt().float().clamp_min(1e-6)
    for probe in probes:
        probe.mean.copy_(mean.float())
        probe.std.copy_(std)

    total_tokens = lengths[rows].sum()
    positive_tokens = lengths[rows][labels[rows] == 1].sum()
    token_weight = {1: total_tokens / (2 * positive_tokens), 0: total_tokens / (2 * (total_tokens - positive_tokens))}
    optimizers = [torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=settings["weight_decay"])
                  for probe, lr in zip(probes, lrs or [settings["lr"]] * len(probes))]
    rng = np.random.default_rng(settings["seed"])
    for probe in probes:
        probe.train()
    for _ in range(settings["epochs"]):
        for batch in token_batches(rows, lengths, settings["batch_tokens"], rng):
            batch = np.asarray(batch)
            features, mask = feature_batch(arrays, offsets, batch, device)
            target = torch.tensor(labels[batch], dtype=torch.float32, device=device)
            weight = torch.tensor([token_weight[int(label)] for label in labels[batch]], device=device)
            for probe, optimizer in zip(probes, optimizers):
                logits = probe(features, mask)
                loss = F.binary_cross_entropy_with_logits(
                    logits, target[:, None, None].expand_as(logits), reduction="none"
                )
                loss = (loss * (weight[:, None] * mask)[..., None]).sum() / (mask.sum() * logits.shape[-1])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()


def top_blocks(selection_accuracy: Sequence[float], fraction: float) -> np.ndarray:
    """Mask of the ceil(fraction x blocks) blocks with the highest selection accuracy."""
    scores = np.nan_to_num(np.asarray(selection_accuracy, dtype=float), nan=-np.inf)
    keep = np.zeros(scores.size, dtype=bool)
    keep[np.argsort(-scores, kind="stable")[: math.ceil(round(fraction * scores.size, 9))]] = True
    return keep


def save_probe(path, probe: BlockProbe, meta: dict) -> None:
    torch.save({"config": probe.config, "meta": meta, "state": probe.state_dict()}, path)


def load_probe(path, device="cpu") -> tuple[BlockProbe, dict]:
    """(probe, meta) saved by :func:`save_probe`; meta holds the spec, each block's
    selection accuracy and the count thresholds (``count_thresholds[token_aggregation][f"{keep_top:g}"]``)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config, meta = checkpoint["config"], checkpoint["meta"]
    probe = BlockProbe([tuple(b) for b in config["blocks"]], config["width"], config["architecture"],
                       config["token_pooling"], config["hidden"])
    probe.load_state_dict(checkpoint["state"])
    return probe.to(device).eval(), meta


def spec_meta(spec: ProbeSpec) -> dict:
    return {**asdict(spec), "layers": list(spec.layers)}


def accuracy(labels: np.ndarray, scores: np.ndarray) -> float:
    """Fraction of rows where score > 0.5 matches the label."""
    return float(((np.asarray(scores) > 0.5) == np.asarray(labels).astype(bool)).mean())


def balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels).astype(bool)
    predictions = np.asarray(predictions).astype(bool)
    recalls = []
    for target in (True, False):
        mask = labels == target
        if mask.any():
            recalls.append(float((predictions[mask] == target).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")
