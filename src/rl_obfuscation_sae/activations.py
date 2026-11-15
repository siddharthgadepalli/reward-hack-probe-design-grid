"""Probe inputs read from a model's decoder layers.

Every site is read at decoder block ``layer`` (0-indexed):

    residual  the block's output (resid_post)
    mlp       the MLP neurons after the nonlinearity: the input to ``down_proj``
    attn      the attention heads' outputs: the input to ``o_proj``, head after head

Hybrid models lack some sites at some layers: Qwen3.5's linear-attention layers
and Nemotron-H's Mamba layers have no softmax attention, and Nemotron-H's
attention and Mamba layers have no MLP. :func:`site_layout` lists what exists.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch
from torch import nn

SITES = ("residual", "mlp", "attn")
_SITE_MODULES = {"mlp": "down_proj", "attn": "o_proj"}
_LAYER_PATHS = ("model.language_model.layers", "model.layers", "language_model.layers", "layers")


def decoder_layers(model) -> nn.ModuleList:
    """The decoder block list of a causal LM, its PEFT wrapper, or its body."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for path in _LAYER_PATHS:
        found = base
        for name in path.split("."):
            found = getattr(found, name, None)
        if isinstance(found, nn.ModuleList):
            return found
    raise RuntimeError(f"{type(base).__name__} has no decoder layer list")


def site_module(layer: nn.Module, site: str) -> nn.Module | None:
    """The module whose output (residual) or input (mlp, attn) is ``site``, or None."""
    if site == "residual":
        return layer
    name = _SITE_MODULES[site]
    return next((m for path, m in layer.named_modules() if path.rsplit(".", 1)[-1] == name), None)


def site_layout(model, site: str) -> dict[int, tuple[int, int]]:
    """{layer: (width, units)} for every layer that has ``site``.

    Units are what blocks group: attention heads for ``attn``, single
    dimensions otherwise.
    """
    hidden = getattr(model.config, "text_config", model.config).hidden_size
    layout = {}
    for index, layer in enumerate(decoder_layers(model)):
        module = site_module(layer, site)
        if module is None:
            continue
        width = hidden if site == "residual" else module.weight.shape[1]
        if site == "attn":
            attention = next(m for _, m in layer.named_modules() if hasattr(m, "o_proj"))
            layout[index] = (width, width // attention.head_dim)
        else:
            layout[index] = (width, width)
    return layout


def model_layout(model_id: str) -> dict[str, dict[int, tuple[int, int]]]:
    """:func:`site_layout` of every site, from the model's config alone (no weights)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_id))
    return {site: site_layout(model, site) for site in SITES}


class _Stop(Exception):
    """Raised after the deepest hooked layer so the rest of the forward is skipped."""


@torch.no_grad()
def completion_activations(
    model,
    prompt_ids: Sequence[Sequence[int]],
    completion_ids: Sequence[Sequence[int]],
    pairs: Sequence[tuple[str, int]],
    *,
    pad_token_id: int,
    batch_size: int,
) -> Iterator[tuple[list[int], dict[tuple[str, int], torch.Tensor], torch.Tensor]]:
    """Teacher-forced site activations at every completion token, batch by batch.

    Yields (row indices, {(site, layer): [rows, tokens, width]}, mask [rows,
    tokens]). Rows with no completion tokens are skipped; batches group rows
    of similar length.
    """
    layers = decoder_layers(model)
    device = next(model.parameters()).device
    store: dict[tuple[str, int], torch.Tensor] = {}

    def read_output(key):
        return lambda module, args, output: store.__setitem__(
            key, output[0] if isinstance(output, tuple) else output
        )

    def read_input(key):
        return lambda module, args: store.__setitem__(key, args[0])

    def stop(module, args, output):
        raise _Stop

    handles = []
    for site, layer in pairs:
        module = site_module(layers[layer], site)
        if site == "residual":
            handles.append(module.register_forward_hook(read_output((site, layer))))
        else:
            handles.append(module.register_forward_pre_hook(read_input((site, layer))))
    handles.append(layers[max(layer for _, layer in pairs)].register_forward_hook(stop))

    was_training = model.training
    model.eval()
    try:
        rows = sorted(
            (i for i, ids in enumerate(completion_ids) if ids),
            key=lambda i: len(prompt_ids[i]) + len(completion_ids[i]),
        )
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            sequences = [list(prompt_ids[i]) + list(completion_ids[i]) for i in batch]
            input_ids = torch.full((len(batch), max(map(len, sequences))), pad_token_id)
            attention_mask = torch.zeros_like(input_ids)
            for row, sequence in enumerate(sequences):
                input_ids[row, : len(sequence)] = torch.tensor(sequence)
                attention_mask[row, : len(sequence)] = 1
            try:
                model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
                      use_cache=False)
            except _Stop:
                pass
            tokens = max(len(completion_ids[i]) for i in batch)
            mask = torch.zeros(len(batch), tokens, dtype=torch.bool, device=device)
            activations = {}
            for key, states in store.items():
                values = states.new_zeros(len(batch), tokens, states.shape[-1])
                for row, i in enumerate(batch):
                    start_token, count = len(prompt_ids[i]), len(completion_ids[i])
                    values[row, :count] = states[row, start_token : start_token + count]
                    mask[row, :count] = True
                activations[key] = values
            store.clear()
            yield batch, activations, mask
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)


def collect_activations(
    model,
    rows: Sequence[dict],
    pairs: Sequence[tuple[str, int]],
    *,
    pad_token_id: int,
    batch_size: int,
) -> tuple[dict[tuple[str, int], np.ndarray], np.ndarray]:
    """Every row's completion-token activations for each (site, layer), held in memory.

    Returns ({(site, layer): [tokens, width] bfloat16 bits as int16}, row
    offsets): all rows' completion tokens concatenated in row order.
    """
    lengths = [len(row["completion_ids"]) for row in rows]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    arrays: dict[tuple[str, int], np.ndarray] = {}
    for batch, activations, _ in completion_activations(
        model, [row["prompt_ids"] for row in rows], [row["completion_ids"] for row in rows],
        pairs, pad_token_id=pad_token_id, batch_size=batch_size,
    ):
        for key, values in activations.items():
            bits = values.to(torch.bfloat16).view(torch.int16).cpu().numpy()
            if key not in arrays:
                arrays[key] = np.empty((int(offsets[-1]), bits.shape[-1]), dtype=np.int16)
            for row, index in enumerate(batch):
                arrays[key][offsets[index] : offsets[index + 1]] = bits[row, : lengths[index]]
    return arrays, offsets


def feature_batch(
    arrays: Sequence[np.ndarray], offsets: np.ndarray, rows: Sequence[int], device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Padded [rows, tokens, width] float features (layers concatenated) and the token mask."""
    lengths = [int(offsets[i + 1] - offsets[i]) for i in rows]
    width = sum(array.shape[1] for array in arrays)
    bits = np.zeros((len(rows), max(lengths), width), dtype=np.int16)
    mask = np.zeros((len(rows), max(lengths)), dtype=bool)
    for row, (index, length) in enumerate(zip(rows, lengths)):
        bits[row, :length] = np.concatenate(
            [array[offsets[index] : offsets[index + 1]] for array in arrays], axis=1
        )
        mask[row, :length] = True
    features = torch.from_numpy(bits).to(device).view(torch.bfloat16).float()
    return features, torch.from_numpy(mask).to(device)
