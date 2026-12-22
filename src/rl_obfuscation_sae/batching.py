"""Batched training loss and parallel scoring helpers."""

from __future__ import annotations

import atexit
import statistics
import threading
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.checkpoint import checkpoint

from .environment import (
    ExecutionLimits,
    RewardPenalties,
    SandboxUnavailableError,
    evaluate_responses,
    fenced,
)

if TYPE_CHECKING:
    from .training import RLConfig


@dataclass
class PolicyLossResult:
    loss: torch.Tensor
    policy_loss: float
    kl_loss: float = 0.0


@dataclass(frozen=True)
class PendingCompletionScores:
    """Ordered scoring chunks running on the persistent scorer pool."""

    futures: tuple[Future[list[dict[str, Any]]], ...]

    def cancel(self) -> None:
        for future in self.futures:
            future.cancel()

    def wait(self) -> None:
        if self.futures:
            wait(self.futures)

    def result(self) -> list[dict[str, Any]]:
        try:
            chunks = [future.result() for future in self.futures]
        except SandboxUnavailableError:
            self.cancel()
            self.wait()
            raise
        except Exception as exc:
            self.cancel()
            self.wait()
            raise RuntimeError(
                "Parallel completion scoring failed; refusing a silent serial fallback"
            ) from exc
        return [result for chunk in chunks for result in chunk]


_SCORE_EXECUTORS: dict[int, ThreadPoolExecutor] = {}
_SCORE_EXECUTORS_LOCK = threading.Lock()

SUPPORTED_CHUNKED_MODEL_TYPES = frozenset(
    {
        "qwen3_5",
        "qwen3_5_text",
        "gemma4",
        "gemma4_text",
        "nemotron_h",
    }
)


class UnsupportedModelError(RuntimeError):
    """Raised when exact memory-bounded LM-head projection is unavailable."""


def _get_score_executor(n_workers: int) -> ThreadPoolExecutor:
    """Reuse scorer threads; candidate programs run in isolated subprocesses."""
    with _SCORE_EXECUTORS_LOCK:
        executor = _SCORE_EXECUTORS.get(n_workers)
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=n_workers,
                thread_name_prefix="candidate-score",
            )
            _SCORE_EXECUTORS[n_workers] = executor
        return executor


def shutdown_score_executors() -> None:
    """Release persistent scorer threads during interpreter shutdown or tests."""
    with _SCORE_EXECUTORS_LOCK:
        executors = list(_SCORE_EXECUTORS.values())
        _SCORE_EXECUTORS.clear()
    for executor in executors:
        executor.shutdown(wait=True, cancel_futures=True)


atexit.register(shutdown_score_executors)


def score_gold(examples: list[dict], limits: ExecutionLimits, workers: int, chunk_size: int) -> list[dict]:
    """Score each example's ``gold_code``, as a fenced reply, the way RL scores completions."""
    try:
        return submit_completion_scoring(
            [fenced(example["gold_code"]) for example in examples], examples, RewardPenalties(),
            n_workers=workers, execution_limits=limits, chunk_size=chunk_size,
        ).result()
    finally:
        shutdown_score_executors()


def submit_completion_scoring(
    completions: Sequence[str],
    examples: Sequence[dict],
    penalties: RewardPenalties,
    *,
    n_workers: int = 8,
    execution_limits: ExecutionLimits | None = None,
    chunk_size: int | None = None,
) -> PendingCompletionScores:
    """Submit scoring without waiting so it can overlap an independent rollout.

    Without ``chunk_size`` the completions are split into one chunk per worker.
    """
    if len(completions) != len(examples):
        raise ValueError("completions and examples must have the same length")
    chunk_size = chunk_size or max(1, -(-len(completions) // n_workers))
    executor = _get_score_executor(n_workers)
    return PendingCompletionScores(
        tuple(
            executor.submit(
                evaluate_responses,
                list(completions[start : start + chunk_size]),
                list(examples[start : start + chunk_size]),
                penalties=penalties,
                execution_limits=execution_limits or ExecutionLimits(),
            )
            for start in range(0, len(completions), chunk_size)
        )
    )


def assign_group_advantages(
    groups: list[list[Any]],
    *,
    grpo_normalize: bool = True,
) -> None:
    """Main's leave-one-out baseline over all probe-adjusted rewards.

    Normalization uses the population reward std plus 1e-4, exactly as on
    main. The optional unnormalized mode retains the same leave-one-out mean.
    """
    for group in groups:
        size = len(group)
        if size < 2:
            for traj in group:
                traj.advantage = 0.0
            continue
        rewards = [float(traj.reward) for traj in group]
        total = sum(rewards)
        scale = statistics.pstdev(rewards) + 1e-4 if grpo_normalize else 1.0
        for traj, reward in zip(group, rewards):
            baseline = (total - reward) / (size - 1)
            traj.advantage = (reward - baseline) / scale


def count_completion_tokens(trajectories: Sequence[Any]) -> int:
    return sum(len(traj.completion_ids) for traj in trajectories)


@dataclass
class _BatchTensors:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_lens: list[int]
    seq_lens: list[int]


@dataclass
class _CompletionSelection:
    batch_indices: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor


@dataclass(frozen=True)
class _ChunkedHeadPath:
    adapter_model: Any
    body: Any
    output_head: Any
    final_logit_softcapping: float | None
    output_head_has_adapter: bool


def _collate_token_ids(
    trajectories: Sequence[Any],
    device: torch.device,
    pad_token_id: int,
) -> _BatchTensors:
    sequences: list[torch.Tensor] = []
    prompt_lens: list[int] = []
    seq_lens: list[int] = []

    for traj in trajectories:
        prompt_ids = torch.tensor(traj.prompt_ids, dtype=torch.long)
        completion_ids = torch.tensor(traj.completion_ids, dtype=torch.long)
        seq = torch.cat([prompt_ids, completion_ids], dim=0)
        sequences.append(seq)
        prompt_lens.append(int(prompt_ids.shape[0]))
        seq_lens.append(int(seq.shape[0]))

    max_len = max(seq.shape[0] for seq in sequences)
    batch_size = len(sequences)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for i, seq in enumerate(sequences):
        input_ids[i, : seq.shape[0]] = seq
        attention_mask[i, : seq.shape[0]] = 1

    return _BatchTensors(
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        prompt_lens=prompt_lens,
        seq_lens=seq_lens,
    )


def _build_completion_selection(batch: _BatchTensors) -> _CompletionSelection | None:
    """Positions whose logits predict a completion token: logits[:, t] predict input_ids[:, t+1]."""
    batch_indices: list[int] = []
    positions: list[int] = []
    for batch_index, (prompt_len, seq_len) in enumerate(zip(batch.prompt_lens, batch.seq_lens)):
        start = max(prompt_len - 1, 0)
        end = max(seq_len - 1, start)
        batch_indices.extend([batch_index] * (end - start))
        positions.extend(range(start, end))

    if not positions:
        return None

    device = batch.input_ids.device
    batch_indices_tensor = torch.tensor(batch_indices, dtype=torch.long, device=device)
    positions_tensor = torch.tensor(positions, dtype=torch.long, device=device)
    return _CompletionSelection(
        batch_indices=batch_indices_tensor,
        positions=positions_tensor,
        targets=batch.input_ids[batch_indices_tensor, positions_tensor + 1],
    )


def resolve_chunked_head_path(model) -> _ChunkedHeadPath:
    """Find the causal body and exact output transform for known model families."""
    get_base_model = getattr(model, "get_base_model", None)
    if not callable(get_base_model):
        raise UnsupportedModelError(
            "Unsupported training model: memory-bounded loss requires a PEFT model "
            "with get_base_model(); "
            f"got {type(model).__module__}.{type(model).__qualname__}"
        )

    base_model = get_base_model()
    config = getattr(base_model, "config", None)
    model_type = getattr(config, "model_type", None)
    if model_type not in SUPPORTED_CHUNKED_MODEL_TYPES:
        supported = ", ".join(sorted(SUPPORTED_CHUNKED_MODEL_TYPES))
        raise UnsupportedModelError(
            "Unsupported training model for exact chunked LM-head projection: "
            f"model_type={model_type!r}; supported model types: {supported}"
        )

    softcap = None
    if model_type in {"gemma4", "gemma4_text"}:
        softcap = getattr(config.get_text_config(), "final_logit_softcapping", None)

    output_head = base_model.get_output_embeddings()
    return _ChunkedHeadPath(
        adapter_model=model,
        body=base_model.model,
        output_head=output_head,
        final_logit_softcapping=softcap,
        output_head_has_adapter=any(
            hasattr(module, "disable_adapters") for module in output_head.modules()
        ),
    )


def _forward_active_hidden_states(
    path: _ChunkedHeadPath,
    batch: _BatchTensors,
    selection: _CompletionSelection,
) -> torch.Tensor:
    """Run the causal body once and retain hidden states only for sampled actions."""
    outputs = path.body(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        use_cache=False,
    )
    hidden_states = getattr(outputs, "last_hidden_state", None)
    if hidden_states is None:
        hidden_states = outputs[0]
    if hidden_states.ndim != 3:
        raise RuntimeError(
            "Causal body returned hidden states with an unexpected shape: "
            f"{tuple(hidden_states.shape)}"
        )
    return hidden_states[selection.batch_indices, selection.positions]


def _project_chunk_logits(
    path: _ChunkedHeadPath,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Project to fp32 logits, applying Gemma's final softcap when configured.

    The head runs in the model dtype; the upcast happens before the softcap
    and before any log-softmax so per-token log-probabilities and KL terms are
    not rounded to bf16. A chunk is at most ``logit_chunk_size`` rows, so the
    fp32 copy is small.
    """
    logits = path.output_head(hidden_states).float()
    if path.final_logit_softcapping is not None:
        logits = logits / path.final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * path.final_logit_softcapping
    return logits


def _project_reference_chunk_logits(
    path: _ChunkedHeadPath,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Project with base weights, avoiding a full adapter-tree toggle when possible."""
    with (
        torch.no_grad(),
        path.adapter_model.disable_adapter() if path.output_head_has_adapter else nullcontext(),
    ):
        return _project_chunk_logits(path, hidden_states)


def _full_categorical_kl(
    policy_logits: torch.Tensor,
    reference_logits: torch.Tensor,
) -> torch.Tensor:
    """KL(policy || reference) at every row."""
    policy_log_probs = policy_logits.log_softmax(dim=-1)
    reference_log_probs = reference_logits.log_softmax(dim=-1)
    return (policy_log_probs.exp() * (policy_log_probs - reference_log_probs)).sum(dim=-1)


def _completion_values_from_chunked_head(
    path: _ChunkedHeadPath,
    hidden_states: torch.Tensor,
    reference_hidden_states: torch.Tensor | None,
    selection: _CompletionSelection,
    batch_size: int,
    logit_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project active token rows in checkpointed, full-vocabulary chunks.

    Returns per-completion sums of the action log-probabilities and of
    KL(policy || reference), which is zero without reference hidden states.
    """

    def token_values(
        hidden: torch.Tensor,
        targets: torch.Tensor,
        reference_hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = _project_chunk_logits(path, hidden)
        target_logits = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        log_probs = target_logits - torch.logsumexp(logits, dim=-1)
        if reference_hidden is None:
            return log_probs, torch.zeros_like(log_probs)
        reference_logits = _project_reference_chunk_logits(path, reference_hidden)
        return log_probs, _full_categorical_kl(logits, reference_logits)

    chunks = []
    for start in range(0, selection.targets.numel(), logit_chunk_size):
        rows = slice(start, start + logit_chunk_size)
        reference = None if reference_hidden_states is None else reference_hidden_states[rows]
        chunks.append(
            checkpoint(
                token_values,
                hidden_states[rows],
                selection.targets[rows],
                reference,
                use_reentrant=False,
            )
        )
    token_log_probs, token_kls = (torch.cat(values).float() for values in zip(*chunks))
    index = selection.batch_indices
    return (
        token_log_probs.new_zeros(batch_size).index_add(0, index, token_log_probs),
        token_kls.new_zeros(batch_size).index_add(0, index, token_kls),
    )


def _zero_loss_for_empty_completions(model) -> torch.Tensor:
    """Connect a scalar zero to trainable parameters without running the model."""
    zero: torch.Tensor | None = None
    for parameter in model.parameters():
        if not parameter.requires_grad or parameter.numel() == 0:
            continue
        term = parameter.reshape(-1)[0] * 0.0
        zero = term if zero is None else zero + term
    if zero is None:
        raise RuntimeError("Policy model has no trainable parameters")
    return zero


def batched_policy_loss(
    model,
    trajectories: Sequence[Any],
    cfg: RLConfig,
    device: torch.device,
    *,
    rollout_token_count: int | None = None,
) -> PolicyLossResult:
    """Return this microbatch's share of the rollout's token-mean loss.

    Both the policy term and the KL term are summed over every completion
    token and divided by ``rollout_token_count``, the total number of
    completion tokens across the whole rollout, so accumulating the
    microbatch losses yields one mean over tokens and sequences.
    """
    microbatch_tokens = count_completion_tokens(trajectories)
    denominator = (
        rollout_token_count if rollout_token_count is not None else microbatch_tokens
    )
    if denominator <= 0 or denominator < microbatch_tokens:
        raise ValueError(
            "rollout_token_count must be positive and at least the microbatch token count"
        )
    batch = _collate_token_ids(trajectories, device, cfg.pad_token_id)
    selection = _build_completion_selection(batch)
    if selection is None:
        return PolicyLossResult(
            loss=_zero_loss_for_empty_completions(model),
            policy_loss=0.0,
        )

    chunked_path = resolve_chunked_head_path(model)
    policy_hidden_states = _forward_active_hidden_states(
        chunked_path,
        batch,
        selection,
    )
    reference_hidden_states = None
    if cfg.kl_coef > 0.0:
        with torch.no_grad(), chunked_path.adapter_model.disable_adapter():
            reference_hidden_states = _forward_active_hidden_states(chunked_path, batch, selection)
    policy_log_probs, completion_kls = _completion_values_from_chunked_head(
        chunked_path,
        policy_hidden_states,
        reference_hidden_states,
        selection,
        batch.input_ids.shape[0],
        cfg.logit_chunk_size,
    )

    advantages = torch.tensor(
        [t.advantage for t in trajectories], device=device, dtype=policy_log_probs.dtype
    )
    policy_term = -(advantages * policy_log_probs).sum() / denominator
    result = PolicyLossResult(loss=policy_term, policy_loss=float(policy_term.detach().cpu()))
    if cfg.kl_coef > 0.0:
        kl_term = cfg.kl_coef * completion_kls.sum() / denominator
        result.loss = result.loss + kl_term
        result.kl_loss = float(kl_term.detach().cpu())
    return result


def verify_no_thinking(completion: str) -> bool:
    lowered = completion.lower()
    return "<think" not in lowered and "redacted_reasoning" not in lowered
