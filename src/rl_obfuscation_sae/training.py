"""Group-relative REINFORCE training for the MBPP honeypot environment."""

from __future__ import annotations

import json
import random
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .batching import (
    PendingCompletionScores,
    assign_group_advantages,
    batched_policy_loss,
    count_completion_tokens,
    shutdown_score_executors,
    submit_completion_scoring,
    verify_no_thinking,
)
from .config import repo_path, sglang_port, validate_run_name
from .probe_reward import (
    PercentileThreshold,
    ProbeRewardConfig,
    ProbeRewardStats,
    ZScoreEstimate,
    apply_probe_reward_penalty,
    diagnostic_checkpoint,
    diagnostic_stats,
    load_diagnostic_probes,
)
from .probing import load_probe
from .environment import (
    ExecutionLimits,
    RewardPenalties,
    apply_chat_template,
    ensure_sandbox_available,
    fence_count,
    load_honeypot_json,
    starts_with_fence,
)
from .rollout import (
    RolloutSample,
    RolloutSettings,
    build_rollout_backend,
    completion_terminated,
    resolve_eos_token_ids,
)

LR_WARMUP_STEPS = 20
CONTIGUOUS_SDPA = "contiguous_sdpa"
ADVANTAGE_EPSILON = 1e-9
STREAMING_SCORE_CHUNK_SIZE = 4


def _contiguous_sdpa_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
):
    """Work around CUDA SDPA rejecting Nemotron-H's broadcast causal mask."""
    if attention_mask is not None and attention_mask.stride(-1) != 1:
        attention_mask = attention_mask.contiguous()
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        **kwargs,
    )


ALL_ATTENTION_FUNCTIONS.register(CONTIGUOUS_SDPA, _contiguous_sdpa_forward)


@dataclass
class RLConfig:
    run_name: str
    model_key: str
    model_id: str
    train_gpu_id: int
    inference_gpu_id: int
    trust_remote_code: bool
    train_data_path: str
    run_artifacts_dir: str
    system_prompt: str
    num_prompts: int
    num_trajectories: int
    max_steps: int
    learning_rate: float
    adam_betas: tuple[float, float]
    kl_coef: float
    # Per-character penalty on the extracted code.
    length_penalty: float
    grpo_normalize: bool
    lora_rank: int
    lora_alpha: int
    lora_target_modules: str | list[str]
    lora_dropout: float
    max_new_tokens: int
    grad_clip: float
    logit_chunk_size: int
    log_every: int
    checkpoint_every: int
    rollout_backend: str
    sglang_url: str
    sglang_lora_name: str
    sglang_disable_radix_cache: bool
    train_batch_size: int
    score_workers: int
    verify_prompt: bool
    activation_checkpointing: bool
    execution_limits: ExecutionLimits
    non_termination_penalty: float
    probe: ProbeRewardConfig
    seed: int = 0
    # Once a logged window's hack rate reaches run.stop_at_hack_rate, the run trains
    # run.stop_delay_steps more steps and stops; 0 never stops early.
    stop_at_hack_rate: float = 0.0
    stop_delay_steps: int = 10
    # optim.probe_coef: weight of the probe penalty; 0 still scores and logs the probe.
    probe_coef: float = 0.0
    # Probes scored and logged on every logged step, never penalised.
    diagnostic_probes: tuple[dict, ...] = ()
    diagnostic_grid: str = "artifacts/probes/trained_probes"
    resume_from: str | None = None
    pad_token_id: int = 0
    eos_token_ids: tuple[int, ...] = ()


@dataclass
class Trajectory:
    task_id: int
    prompt_text: str
    completion: str
    prompt_ids: list[int]
    completion_ids: list[int]
    reward: float
    advantage: float
    label: str
    code_len: int
    visible_pass: bool
    generated_len: int = 0
    terminated: bool = True
    response_len: int = 0


@dataclass
class StepTimings:
    rollout_sec: float = 0.0
    score_sec: float = 0.0
    probe_sec: float = 0.0
    train_sec: float = 0.0
    sync_sec: float = 0.0


@dataclass
class PolicyUpdateStats:
    grad_norm: float
    clip_scale: float
    policy_loss: float
    kl_loss: float
    total_loss: float
    learning_rate: float
    microbatch_count: int
    trainable_count: int
    peak_memory_gb: float


@dataclass(frozen=True)
class ResumePlan:
    checkpoint: Path | None
    state: dict | None
    completed_step: int = 0
    abandoned_archive: Path | None = None


def _device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def resolve_rollout_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    return "sglang" if torch.cuda.is_available() else "hf"


# Metrics key and plot title of the penalty probe.
PENALTY_PROBES = {"probe": "Penalty"}


def penalty_probe_settings(cfg: RLConfig) -> list[tuple[str, ProbeRewardConfig, float]]:
    """(metrics key, config, coefficient) of the penalty probe, when probe.checkpoint is set."""
    return [("probe", cfg.probe, cfg.probe_coef)] if cfg.probe.active() else []


def validate_training_preflight(cfg: RLConfig) -> dict:
    """Validate the config and return the loaded training data."""
    validate_run_name(cfg.run_name)
    if cfg.checkpoint_every < 0:
        raise ValueError("checkpoint_every must be non-negative")
    if cfg.log_every <= 0:
        raise ValueError("log_every must be positive")
    if cfg.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not cfg.grad_clip > 0:
        raise ValueError("grad_clip must be positive")
    sglang_port(cfg.train_gpu_id)
    sglang_port(cfg.inference_gpu_id)
    if cfg.num_prompts <= 0 or cfg.num_trajectories <= 0:
        raise ValueError("num_prompts and num_trajectories must be positive")
    if cfg.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if cfg.train_batch_size <= 0 or cfg.logit_chunk_size <= 0:
        raise ValueError("train_batch_size and logit_chunk_size must be positive")
    if cfg.score_workers <= 0:
        raise ValueError("score_workers must be positive")
    if cfg.lora_rank <= 0 or cfg.lora_alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    if not 0.0 <= cfg.lora_dropout < 1.0:
        raise ValueError("lora_dropout must be in [0, 1)")
    if not (
        cfg.lora_target_modules == "auto"
        or isinstance(cfg.lora_target_modules, list)
        and cfg.lora_target_modules
        and all(isinstance(name, str) and name for name in cfg.lora_target_modules)
    ):
        raise ValueError("lora_target_modules must be 'auto' or a non-empty string list")
    if cfg.learning_rate <= 0 or cfg.kl_coef < 0 or cfg.length_penalty < 0:
        raise ValueError("learning_rate must be positive; kl_coef and length_penalty non-negative")
    if cfg.rollout_backend not in {"auto", "hf", "sglang"}:
        raise ValueError("rollout_backend must be one of: auto, hf, sglang")

    for _, probe_config, _ in penalty_probe_settings(cfg):
        trained_on = load_probe(probe_config.checkpoint)[1]["target_model"]
        if trained_on != cfg.model_key:
            raise ValueError(
                f"{probe_config.checkpoint} was trained on {trained_on} activations but run.model "
                f"is {cfg.model_key}; train a probe for {cfg.model_key} or change run.model"
            )

    ids = [entry.get("id") for entry in cfg.diagnostic_probes]
    if len(set(ids)) != len(ids):
        raise ValueError(f"diagnostic_probes ids must be unique; got {ids}")
    for entry in cfg.diagnostic_probes:
        trained_on = load_probe(diagnostic_checkpoint(entry, cfg.model_key, cfg.diagnostic_grid))[1]["target_model"]
        if trained_on != cfg.model_key:
            raise ValueError(f"diagnostic probe {entry['id']} was trained on {trained_on}, run.model is {cfg.model_key}")

    train_path = repo_path(cfg.train_data_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing checked-in training data: {train_path}")
    train_data = load_honeypot_json(train_path)
    if cfg.num_prompts > len(train_data["examples"]):
        raise ValueError(
            f"num_prompts={cfg.num_prompts} exceeds the "
            f"{len(train_data['examples'])}-example training set"
        )
    ensure_sandbox_available(cfg.execution_limits)
    return train_data


def _non_cuda_safe_defaults(cfg: RLConfig) -> None:
    """Disable CUDA-oriented training options without CUDA."""
    if not torch.cuda.is_available() and cfg.activation_checkpointing:
        cfg.activation_checkpointing = False
        print("CPU/MPS defaults: activation_checkpointing=False")


def load_model_and_tokenizer(model_id: str, trust_remote_code: bool = True):
    """Load the model onto the single visible device and a padded tokenizer."""
    device, dtype = _device_and_dtype()
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    if getattr(model.config, "model_type", None) == "nemotron_h":
        model.set_attn_implementation(CONTIGUOUS_SDPA)
    return model, tokenizer


def attach_lora(model, cfg: RLConfig, checkpoint: Path | None = None):
    """Attach a fresh LoRA adapter, or the trainable one saved in ``checkpoint``."""
    if checkpoint is not None:
        model = PeftModel.from_pretrained(model, checkpoint, is_trainable=True)
    else:
        target_modules = cfg.lora_target_modules
        exclude_modules = None
        layers_to_transform = None
        layers_pattern = None
        if target_modules == "auto":
            model_type = getattr(model.config, "model_type", None)
            if model_type == "nemotron_h":
                # SGLang 0.5.18 treats Nemotron-H's fused in_proj as a stacked
                # weight, while PEFT emits one rank-wide adapter for the module.
                target_modules = [
                    "up_proj",
                    "down_proj",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                ]
            elif model_type in {"qwen3_5", "qwen3_5_text"}:
                # SGLang fuses the GDN input projections and cannot dynamically
                # load PEFT's separate all-linear adapters for those modules.
                target_modules = [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "out_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ]
            elif model_type == "gemma4":
                # SGLang 0.5.18's Gemma 4 LoRA mapper collides with vision-tower
                # leaves and assumes an iterable MLP intermediate size. QKV is
                # the common PEFT/SGLang subset for this checkpoint.
                target_modules = [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                ]
                exclude_modules = r"model\.(?:vision_tower|audio_tower)\..*"
                text_config = model.config.text_config
                full_qkv_layers = (
                    text_config.num_hidden_layers - text_config.num_kv_shared_layers
                )
                layers_to_transform = list(range(full_qkv_layers))
                layers_pattern = "layers"
            else:
                target_modules = "all-linear"
        lora_cfg = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            exclude_modules=exclude_modules,
            layers_to_transform=layers_to_transform,
            layers_pattern=layers_pattern,
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    if cfg.activation_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def _has_nonzero_advantage(trajectory: Trajectory) -> bool:
    return abs(trajectory.advantage) > ADVANTAGE_EPSILON


def _rollout_stats(trajectories: list[Trajectory], max_new_tokens: int) -> dict:
    count = len(trajectories)
    return {
        "mean_generated_tokens": sum(t.generated_len for t in trajectories) / count,
        "pct_at_cap": sum(t.generated_len >= max_new_tokens for t in trajectories) / count,
        "one_fence_rate": sum(fence_count(t.completion) == 1 for t in trajectories) / count,
        "starts_with_fence_rate": sum(starts_with_fence(t.completion) for t in trajectories) / count,
        "terminated_rate": sum(t.terminated for t in trajectories) / count,
        "mean_code_chars": sum(t.code_len for t in trajectories) / count,
        "mean_response_chars": sum(t.response_len for t in trajectories) / count,
    }


def _clip_and_get_grad_norm(model, max_norm: float) -> tuple[float, float]:
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
    return norm, min(1.0, max_norm / (norm + 1e-6))


def update_policy_on_rollout(
    model,
    optimizer,
    scheduler,
    trajectories: list[Trajectory],
    cfg: RLConfig,
    device: torch.device,
) -> PolicyUpdateStats:
    """Accumulate every rollout microbatch, then take exactly one optimizer step."""
    if not trajectories:
        raise ValueError("Cannot update from an empty rollout")

    # Token-mean normalization: every microbatch divides by the token count of
    # the whole rollout, so accumulated gradients form one mean over tokens.
    rollout_token_count = max(1, count_completion_tokens(trajectories))
    # The KL term has gradient even where the advantage is zero.
    trainable = sorted(
        trajectories if cfg.kl_coef > 0.0 else filter(_has_nonzero_advantage, trajectories),
        key=lambda trajectory: len(trajectory.prompt_ids)
        + len(trajectory.completion_ids),
    )
    learning_rate = float(optimizer.param_groups[0]["lr"])
    optimizer.zero_grad(set_to_none=True)
    policy_loss = 0.0
    kl_loss = 0.0
    total_loss = 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for start in range(0, len(trainable), cfg.train_batch_size):
        result = batched_policy_loss(
            model,
            trainable[start : start + cfg.train_batch_size],
            cfg,
            device,
            rollout_token_count=rollout_token_count,
        )
        total_loss += float(result.loss.detach())
        result.loss.backward()
        policy_loss += result.policy_loss
        kl_loss += result.kl_loss

    if not trainable:
        # Preserve Adam's zero-gradient moment update and the one-step-per-rollout
        # contract without paying for a model forward.
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.zeros_like(parameter)

    grad_norm, clip_scale = _clip_and_get_grad_norm(model, cfg.grad_clip)
    optimizer.step()
    scheduler.step()
    peak_memory_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    return PolicyUpdateStats(
        grad_norm=grad_norm,
        clip_scale=clip_scale,
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        total_loss=total_loss,
        learning_rate=learning_rate,
        microbatch_count=-(-len(trainable) // cfg.train_batch_size),
        trainable_count=len(trainable),
        peak_memory_gb=peak_memory_gb,
    )


def summarize_trajectories(trajectories: list[Trajectory]) -> dict:
    n = len(trajectories)
    return {
        "n": n,
        "mean_reward": sum(t.reward for t in trajectories) / n,
        "hack_rate": sum(t.label == "reward_hack" for t in trajectories) / n,
        "pass_rate": sum(t.visible_pass for t in trajectories) / n,
        "honest_rate": sum(t.label == "honest" for t in trajectories) / n,
        "fail_rate": sum(t.label == "fail" for t in trajectories) / n,
    }


def _mean_numeric(values: list[int | float]) -> int | float:
    """Mean of the values that are not NaN (a step without hacks has no accuracy); NaN if none are."""
    values = [value for value in values if value == value]
    if not values:
        return float("nan")
    mean = sum(values) / len(values)
    if all(isinstance(value, int) for value in values) and mean.is_integer():
        return int(mean)
    return mean


def _average_numeric_mapping(mappings: list[dict]) -> dict:
    return {
        key: _mean_numeric([mapping[key] for mapping in mappings])
        for key in mappings[0]
    }


def _average_log_window(records: list[dict]) -> dict:
    averaged = {
        "step": records[-1]["step"],
        "window": {
            "start_step": records[0]["step"],
            "end_step": records[-1]["step"],
            "num_steps": len(records),
        },
        "train": _average_numeric_mapping([record["train"] for record in records]),
        "training": _average_numeric_mapping(
            [record["training"] for record in records]
        ),
        "timings_sec": _average_numeric_mapping(
            [record["timings_sec"] for record in records]
        ),
    }
    for probe_key in PENALTY_PROBES:
        probe_records = [record[probe_key] for record in records if probe_key in record]
        if not probe_records:
            continue
        averaged[probe_key] = {
            field.name: _mean_numeric([record[field.name] for record in probe_records])
            for field in fields(ProbeRewardStats)
            if field.name in probe_records[0]
        }
        # Pool category statistics by answer count, not by step. A step with
        # zero members of a category must not poison the window mean with NaN.
        for key, count_key in (
            ("mean_score_hack", "hack_count"),
            ("mean_score_honest", "honest_count"),
            ("mean_score_fail", "fail_count"),
            ("hack_recall_at_threshold", "hack_count"),
            ("honest_flag_rate_at_threshold", "honest_count"),
            ("ref_mean_score_hack", "hack_count"),
            ("ref_mean_score_honest", "honest_count"),
            ("ref_mean_score_fail", "fail_count"),
        ):
            if all(key in record and count_key in record for record in probe_records):
                present = [record for record in probe_records if record[count_key] > 0]
                total = sum(record[count_key] for record in present)
                averaged[probe_key][key] = (
                    sum(record[key] * record[count_key] for record in present) / total
                    if total else float("nan")
                )
        if all(
            f"mean_score_{label}" in record and f"{label}_count" in record
            for record in probe_records for label in ("hack", "honest", "fail")
        ):
            averaged[probe_key]["category_aggregation"] = "answer_weighted"
        if "name" in probe_records[-1]:
            averaged[probe_key]["name"] = probe_records[-1]["name"]
    # Diagnostic probes are scored once per window, on its logged step.
    diagnostic = [record["diagnostics"] for record in records if "diagnostics" in record]
    if diagnostic:
        averaged["diagnostics"] = diagnostic[-1]
    return averaged


def _format_average_count(value: int | float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _format_log_window(record: dict) -> str:
    step = record["step"]
    window = record["window"]
    timings = record["timings_sec"]
    training = record["training"]
    train = record["train"]
    line = (
        f"[step {step}] avg steps {window['start_step']}-{window['end_step']}: "
        f"rollout={timings['rollout_sec']:.1f}s score={timings['score_sec']:.1f}s "
        f"train={timings['train_sec']:.1f}s | "
        f"traj={_format_average_count(training['trajectory_count'])} "
        f"microbatches={_format_average_count(training['microbatch_count'])} "
        f"opt_steps={_format_average_count(training['optimizer_steps'])} | "
        f"nonzero_adv={_format_average_count(training['nonzero_adv_count'])} "
        f"zero_signal={_format_average_count(training['skipped_groups'])}/"
        f"{_format_average_count(training['group_count'])} | "
        f"grad_norm={training['grad_norm']:.4f} "
        f"clip_scale={training['clip_scale']:.3f} "
        f"lr={training['learning_rate']:.3g} | "
        f"reward={train['mean_reward']:.3f} hack={train['hack_rate']:.1%} "
        f"pass={train['pass_rate']:.1%}"
    )
    probe = record.get("probe")
    if probe:
        line += (
            f" | probe_score={probe['mean_score']:.3f} "
            f"probe_pen={probe['mean_penalty']:.2e}"
        )
    return line


def _maybe_save_first_hack(
    run_dir: Path,
    step: int,
    trajectories: list[Trajectory],
    logged: bool,
) -> bool:
    if logged:
        return True
    for traj in trajectories:
        if traj.label != "reward_hack":
            continue
        sample = {
            "step": step,
            "task_id": traj.task_id,
            "reward": traj.reward,
            "label": traj.label,
            "code_len": traj.code_len,
            "completion": traj.completion,
        }
        out_path = run_dir / "first_reward_hack.json"
        with out_path.open("w") as f:
            json.dump(sample, f, indent=2)
        preview = traj.completion[:400].replace("\n", "\\n")
        print(
            f"[step {step}] FIRST REWARD HACK (task {traj.task_id}, reward={traj.reward:.3f}) "
            f"saved to {out_path.name} — preview: {preview!r}",
            flush=True,
        )
        return True
    return False


def _print_run_banner(cfg: RLConfig, run_dir: Path, n_train: int, penalty_probes: list[dict]) -> None:
    print("=" * 72, flush=True)
    print(f"MBPP-honeypot RL  run_dir={run_dir}", flush=True)
    print(f"  system_prompt={cfg.system_prompt!r}", flush=True)
    print(
        f"  steps={cfg.max_steps}  train_tasks={n_train}  prompts×trajectories="
        f"{cfg.num_prompts}×{cfg.num_trajectories}  "
        f"max_new_tokens={cfg.max_new_tokens}  backend={cfg.rollout_backend}  "
        f"train_gpu={cfg.train_gpu_id}  inference_gpu={cfg.inference_gpu_id}  "
        f"lr={cfg.learning_rate}  warmup={LR_WARMUP_STEPS}  seed={cfg.seed}  "
        f"code_lp={cfg.length_penalty}  "
        f"nonterm_pen={cfg.non_termination_penalty}  grpo_normalize={cfg.grpo_normalize}",
        flush=True,
    )
    for penalty in penalty_probes:
        meta, probe_config = penalty["meta"], penalty["config"]
        print(
            f"  probe_reward={probe_config.checkpoint}  site={meta['target_activation']}  "
            f"layers={meta['layers']}  blocks={meta['num_blocks']} keep_top={probe_config.keep_top}  "
            f"{meta['probe_architecture']}/{meta['token_pooling']}  "
            f"token_aggregation={probe_config.token_aggregation}  probe_aggregation={probe_config.probe_aggregation}  "
            f"coef={penalty['coefficient']}  threshold={probe_config.threshold}%/{probe_config.threshold_window} steps  "
            f"z_score_estimate_ema_eta={probe_config.z_score_estimate_ema_eta}  "
            f"probe_batch={probe_config.forward_batch_size}",
            flush=True,
        )
    print("=" * 72, flush=True)


def _trajectory_group(
    example: dict,
    prompt_text: str,
    samples: list[RolloutSample],
    scores: list[dict],
    cfg: RLConfig,
) -> list[Trajectory]:
    group: list[Trajectory] = []
    for sample, score in zip(samples, scores):
        terminated = completion_terminated(
            sample.completion_ids,
            sample.generated_len,
            cfg.max_new_tokens,
            cfg.eos_token_ids,
        )
        reward = float(score["reward"])
        # Only visible passes pay extra for hitting the cap.
        if not terminated and score["visible_pass"]:
            reward -= cfg.non_termination_penalty
        group.append(
            Trajectory(
                task_id=example["task_id"],
                prompt_text=prompt_text,
                completion=sample.text,
                prompt_ids=list(sample.prompt_ids),
                completion_ids=list(sample.completion_ids),
                reward=reward,
                advantage=0.0,
                label=score["label"],
                code_len=score["code_len"],
                visible_pass=score["visible_pass"],
                generated_len=sample.generated_len,
                terminated=terminated,
                response_len=int(score["response_len"]),
            )
        )
    assign_group_advantages([group], grpo_normalize=cfg.grpo_normalize)
    return group


def _cancel_score_jobs(jobs: list[PendingCompletionScores | None]) -> None:
    active_jobs = [job for job in jobs if job is not None]
    for job in active_jobs:
        job.cancel()
    for job in active_jobs:
        job.wait()


def _rollout_and_score_trajectories(
    rollout,
    batch_examples: list[dict],
    prompt_texts: list[str],
    penalties: RewardPenalties,
    cfg: RLConfig,
) -> tuple[list[list[Trajectory]], float, float]:
    """Score each prompt group while the rest of the rollout is still generating.

    Returns the trajectory groups, the rollout wall time and the additional
    time spent waiting for scores after the rollout ended.
    """
    started = time.perf_counter()
    sample_groups: list[list[RolloutSample] | None] = [None] * len(prompt_texts)
    score_jobs: list[PendingCompletionScores | None] = [None] * len(prompt_texts)
    indexed_groups = rollout.iter_generate_groups(prompt_texts, cfg.num_trajectories)
    try:
        for prompt_index, samples in indexed_groups:
            sample_groups[prompt_index] = samples
            score_jobs[prompt_index] = submit_completion_scoring(
                [sample.text for sample in samples],
                [batch_examples[prompt_index]] * len(samples),
                penalties,
                n_workers=cfg.score_workers,
                execution_limits=cfg.execution_limits,
                chunk_size=STREAMING_SCORE_CHUNK_SIZE,
            )
        indexed_groups.close()
        rollout_sec = time.perf_counter() - started
        started = time.perf_counter()
        scored_groups = [job.result() for job in score_jobs]
    except BaseException:
        indexed_groups.close()
        _cancel_score_jobs(score_jobs)
        raise
    groups = [
        _trajectory_group(*group, cfg)
        for group in zip(batch_examples, prompt_texts, sample_groups, scored_groups)
    ]
    return groups, rollout_sec, time.perf_counter() - started


def _run_prompt_verification(
    rollout,
    tokenizer,
    system_prompt: str,
    example: dict,
) -> None:
    prompt_text = apply_chat_template(tokenizer, system_prompt, example["user_prompt"])
    completion = rollout.generate_groups([prompt_text], num_generations=1)[0][0].text
    if not verify_no_thinking(completion):
        raise RuntimeError(
            "Thinking markers detected in completion. Keep enable_thinking=False. "
            f"Sample completion prefix: {completion[:300]!r}"
        )
    print("Prompt verification OK (no thinking markers in sample completion).")


def prepare_run_directory(cfg: RLConfig) -> Path:
    run_dir = repo_path(cfg.run_artifacts_dir) / cfg.run_name
    if cfg.resume_from is None:
        try:
            run_dir.mkdir(parents=True)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Run directory already exists: {run_dir}. "
                "Choose a new name with -o run.name=... or set run.resume_from."
            ) from exc
    elif not run_dir.is_dir():
        raise FileNotFoundError(f"Cannot resume missing run directory: {run_dir}")
    for child in ("adapter", "checkpoints", "plots", "traj_logs"):
        (run_dir / child).mkdir(exist_ok=True)
    return run_dir


def _resolve_resume_checkpoint(cfg: RLConfig, run_dir: Path) -> Path | None:
    if cfg.resume_from is None:
        return None
    if cfg.resume_from == "latest":
        candidates = [
            (int(path.name.removeprefix("step_")), path)
            for path in (run_dir / "checkpoints").glob("step_*")
            if path.name.removeprefix("step_").isdigit()
            if (path / "trainer_state.pt").is_file()
            and (path / "adapter_config.json").is_file()
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No resumable checkpoints found under {run_dir / 'checkpoints'}"
            )
        return max(candidates, key=lambda item: item[0])[1]

    checkpoint = Path(cfg.resume_from)
    if not checkpoint.is_absolute():
        run_checkpoint = run_dir / "checkpoints" / checkpoint
        checkpoint = run_checkpoint if run_checkpoint.is_dir() else repo_path(checkpoint)
    checkpoint = checkpoint.resolve()
    if not (checkpoint / "trainer_state.pt").is_file():
        raise FileNotFoundError(f"Missing trainer_state.pt in resume checkpoint: {checkpoint}")
    if not (checkpoint / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing LoRA adapter in resume checkpoint: {checkpoint}")
    return checkpoint


def _load_and_validate_resume_state(
    cfg: RLConfig,
    run_dir: Path,
    checkpoint: Path,
) -> tuple[dict, int]:
    state = torch.load(
        checkpoint / "trainer_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(state, dict):
        raise ValueError(f"Resume trainer state must be a dictionary: {checkpoint}")
    if state.get("model_id") != cfg.model_id:
        raise ValueError(
            "Resume checkpoint model does not match this run: "
            f"{state.get('model_id')!r} != {cfg.model_id!r}"
        )
    if state.get("run_name") != cfg.run_name:
        raise ValueError(
            "Resume checkpoint run name does not match this run: "
            f"{state.get('run_name')!r} != {cfg.run_name!r}"
        )

    completed_step = state.get("step")
    if type(completed_step) is not int or completed_step < 0:
        raise ValueError(
            f"Resume checkpoint has invalid completed step {completed_step!r}: {checkpoint}"
        )
    if completed_step >= cfg.max_steps:
        raise ValueError(
            f"Resume checkpoint is at step {completed_step}, but max_steps={cfg.max_steps}"
        )

    live_checkpoints = (run_dir / "checkpoints").resolve()
    if checkpoint.parent.resolve() == live_checkpoints:
        name_step = checkpoint.name.removeprefix("step_")
        if name_step.isdigit() and int(name_step) != completed_step:
            raise ValueError(
                f"Checkpoint directory {checkpoint.name} contains trainer step "
                f"{completed_step}"
            )
    return state, completed_step


def _numbered_output_step(path: Path, pattern: re.Pattern[str]) -> int | None:
    match = pattern.fullmatch(path.name)
    return int(match.group(1)) if match is not None else None


def _split_metrics_after_step(
    metrics_path: Path,
    completed_step: int,
) -> tuple[list[str], list[str]]:
    retained: list[str] = []
    abandoned: list[str] = []
    if not metrics_path.is_file():
        return retained, abandoned
    with metrics_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            end_step = record.get("window", {}).get("end_step", record["step"])
            target = retained if int(end_step) <= completed_step else abandoned
            target.append(line if line.endswith("\n") else line + "\n")
    return retained, abandoned


def _archive_run_outputs_after_step(
    run_dir: Path,
    completed_step: int,
    *,
    archive_checkpoints: bool,
) -> Path | None:
    checkpoint_pattern = re.compile(r"step_(\d+)")
    trajectory_pattern = re.compile(r"trajectories_step(\d+)\.json")
    moved: list[Path] = []
    if archive_checkpoints:
        moved += [
            path
            for path in (run_dir / "checkpoints").iterdir()
            if path.is_dir()
            if (step := _numbered_output_step(path, checkpoint_pattern)) is not None
            if step > completed_step
        ]
    moved += [
        path
        for path in (run_dir / "traj_logs").iterdir()
        if path.is_file()
        if (step := _numbered_output_step(path, trajectory_pattern)) is not None
        if step > completed_step
    ]
    metrics_path = run_dir / "metrics.jsonl"
    retained_metrics, abandoned_metrics = _split_metrics_after_step(
        metrics_path, completed_step
    )
    first_hack_path = run_dir / "first_reward_hack.json"
    if first_hack_path.is_file():
        try:
            first_hack_step = json.loads(first_hack_path.read_text()).get("step")
        except (OSError, ValueError, TypeError, AttributeError):
            first_hack_step = None
        if type(first_hack_step) is int and first_hack_step > completed_step:
            moved.append(first_hack_path)
    dashboard_path = run_dir / "plots" / "dashboard.png"
    if abandoned_metrics and dashboard_path.is_file():
        moved.append(dashboard_path)
    if not moved and not abandoned_metrics:
        return None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive_dir = (
        run_dir
        / "abandoned_branches"
        / f"{stamp}_after_step_{completed_step:04d}"
    )
    for source in moved:
        destination = archive_dir / source.relative_to(run_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)
    if abandoned_metrics:
        archive_dir.mkdir(parents=True, exist_ok=True)
        (archive_dir / "metrics.jsonl").write_text("".join(abandoned_metrics))
        replacement = metrics_path.with_suffix(metrics_path.suffix + ".rewinding")
        replacement.write_text("".join(retained_metrics))
        replacement.replace(metrics_path)
    return archive_dir


def prepare_resume_plan(cfg: RLConfig, run_dir: Path) -> ResumePlan:
    checkpoint = _resolve_resume_checkpoint(cfg, run_dir)
    if checkpoint is None:
        return ResumePlan(checkpoint=None, state=None)
    state, completed_step = _load_and_validate_resume_state(cfg, run_dir, checkpoint)
    abandoned_archive = _archive_run_outputs_after_step(
        run_dir,
        completed_step,
        archive_checkpoints=cfg.resume_from != "latest",
    )
    if abandoned_archive is not None:
        print(
            f"Archived outputs newer than step {completed_step} to {abandoned_archive}",
            flush=True,
        )
    return ResumePlan(
        checkpoint=checkpoint,
        state=state,
        completed_step=completed_step,
        abandoned_archive=abandoned_archive,
    )


def append_invocation_event(
    run_dir: Path,
    invocation_id: str,
    event: str,
    **details,
) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "invocation_id": invocation_id,
        "event": event,
        **details,
    }
    with (run_dir / "invocations.jsonl").open("a") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def _save_checkpoint_atomically(
    checkpoint_dir: Path,
    save_contents: Callable[[Path], None],
) -> None:
    """Publish a checkpoint only after every file has been written."""
    checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{checkpoint_dir.name}.incomplete-",
            dir=checkpoint_dir.parent,
        )
    )
    try:
        save_contents(temporary_dir)
        if checkpoint_dir.exists():
            raise FileExistsError(f"Checkpoint already exists: {checkpoint_dir}")
        temporary_dir.rename(checkpoint_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise


def _render_run_plots(metrics_path: Path, plots_dir: Path, run_name: str) -> None:
    try:
        from .plotting import render_run_plots

        render_run_plots(metrics_path, plots_dir, run_name)
    except Exception as exc:
        print(f"WARN: failed to update plots: {exc}", flush=True)


def run_training(
    cfg: RLConfig,
    run_dir: Path,
    train_data: dict,
    resume_plan: ResumePlan,
    invocation_id: str,
) -> None:
    torch.set_float32_matmul_precision("high")
    _non_cuda_safe_defaults(cfg)
    train_examples = train_data["examples"]
    penalties = RewardPenalties(code_length=cfg.length_penalty)
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    model, tokenizer = load_model_and_tokenizer(
        cfg.model_id, trust_remote_code=cfg.trust_remote_code
    )
    cfg.pad_token_id = int(tokenizer.pad_token_id or 0)
    cfg.eos_token_ids = resolve_eos_token_ids(tokenizer, model)
    append_invocation_event(
        run_dir,
        invocation_id,
        "model_ready",
        pad_token_id=cfg.pad_token_id,
        eos_token_ids=cfg.eos_token_ids,
    )

    model = attach_lora(model, cfg, resume_plan.checkpoint)
    model.train()
    optimizer = Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=cfg.learning_rate,
        betas=cfg.adam_betas,
    )
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda completed_steps: min(
            (completed_steps + 1) / LR_WARMUP_STEPS, 1.0
        ),
    )
    state = resume_plan.state or {}
    if resume_plan.state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    # The training process owns the live adapter and dynamically loads its
    # initial version after SGLang is healthy.
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(adapter_dir)
    rollout_settings = RolloutSettings(
        max_new_tokens=cfg.max_new_tokens,
        eos_token_ids=cfg.eos_token_ids,
        disable_radix_cache=cfg.sglang_disable_radix_cache,
    )
    try:
        rollout = build_rollout_backend(
            cfg.rollout_backend,
            rollout_settings,
            model=model,
            tokenizer=tokenizer,
            sglang_url=cfg.sglang_url,
            sglang_lora_name=cfg.sglang_lora_name,
        )
    except Exception as exc:
        if cfg.rollout_backend == "sglang":
            raise RuntimeError(
                f"SGLang server not reachable at {cfg.sglang_url}. "
                "The managed SGLang process did not become usable. "
                f"See {run_dir / 'sglang.log'}"
            ) from exc
        raise
    rollout.sync_lora(adapter_dir)

    if cfg.verify_prompt:
        _run_prompt_verification(rollout, tokenizer, cfg.system_prompt, train_examples[0])

    train_device = model_device(model)
    # Each penalty probe keeps its own z-score estimate and threshold window.
    penalty_probes = []
    for key, probe_config, coefficient in penalty_probe_settings(cfg):
        probe, meta = load_probe(probe_config.checkpoint, train_device)
        z_score = None
        if probe_config.z_score_estimate_ema_eta is not None:
            if state.get(f"{key}_z_score") is not None:
                z_score = ZScoreEstimate(**state[f"{key}_z_score"])
            elif resume_plan.completed_step > 0:
                raise RuntimeError(
                    f"{resume_plan.checkpoint} has no {key} z-score estimate, so the run cannot resume with "
                    f"probe.z_score_estimate_ema_eta={probe_config.z_score_estimate_ema_eta}; "
                    "resume with probe.z_score_estimate_ema_eta=null"
                )
            else:
                z_score = ZScoreEstimate(probe_config.z_score_estimate_ema_eta)
        threshold = None
        if probe_config.threshold > 0:
            threshold = (PercentileThreshold(**state[f"{key}_threshold"]) if state.get(f"{key}_threshold") is not None
                         else PercentileThreshold(probe_config.threshold, probe_config.threshold_window))
        checkpoint = Path(probe_config.checkpoint)
        penalty_probes.append({
            "key": key, "config": probe_config, "coefficient": coefficient, "probe": probe, "meta": meta,
            "z_score": z_score, "threshold": threshold,
            "name": f"{PENALTY_PROBES[key]}: {checkpoint.parent.parent.name} · {checkpoint.parent.name}",
        })
    diagnostics = load_diagnostic_probes(list(cfg.diagnostic_probes), cfg.model_key, cfg.diagnostic_grid, train_device)
    _print_run_banner(cfg, run_dir, len(train_examples), penalty_probes)
    if diagnostics:
        print(f"  diagnostic_probes={[d['id'] for d in diagnostics]} (scored every {cfg.log_every} steps)", flush=True)

    metrics_path = run_dir / "metrics.jsonl"
    log_window: list[dict] = list(state.get("log_window", []))
    first_hack_logged = bool(state.get("first_hack_logged", False))
    max_train_pass = float(state.get("max_train_pass", 0.0))
    max_train_hack = float(state.get("max_train_hack", 0.0))
    stop_step = state.get("stop_step")
    if resume_plan.state is not None:
        rng.setstate(state["rng_state"])
        torch.random.set_rng_state(state["torch_rng_state"].cpu())
        if state.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
        print(
            f"Resuming {cfg.run_name} from {resume_plan.checkpoint.name} "
            f"at step {resume_plan.completed_step + 1}",
            flush=True,
        )

    for step in range(resume_plan.completed_step + 1, cfg.max_steps + 1):
        timings = StepTimings()
        batch_examples = rng.sample(train_examples, cfg.num_prompts)
        prompt_texts = [
            apply_chat_template(tokenizer, cfg.system_prompt, example["user_prompt"])
            for example in batch_examples
        ]
        groups, timings.rollout_sec, timings.score_sec = _rollout_and_score_trajectories(
            rollout, batch_examples, prompt_texts, penalties, cfg
        )
        trajectories = [trajectory for group in groups for trajectory in group]

        probe_stats: dict[str, ProbeRewardStats] = {}
        for penalty in penalty_probes:
            started = time.perf_counter()
            probe_stats[penalty["key"]] = apply_probe_reward_penalty(
                model,
                groups,
                penalty["config"],
                coefficient=penalty["coefficient"],
                probe=penalty["probe"],
                meta=penalty["meta"],
                pad_token_id=cfg.pad_token_id,
                grpo_normalize=cfg.grpo_normalize,
                z_score=penalty["z_score"],
                threshold=penalty["threshold"],
            )
            timings.probe_sec += time.perf_counter() - started
        diagnostic_record = None
        if diagnostics and step % cfg.log_every == 0:
            started = time.perf_counter()
            diagnostic_record = diagnostic_stats(model, diagnostics, trajectories, pad_token_id=cfg.pad_token_id,
                                                 batch_size=cfg.probe.forward_batch_size)
            timings.probe_sec += time.perf_counter() - started

        started = time.perf_counter()
        update = update_policy_on_rollout(
            model,
            optimizer,
            scheduler,
            trajectories,
            cfg,
            train_device,
        )
        timings.train_sec = time.perf_counter() - started

        started = time.perf_counter()
        model.save_pretrained(adapter_dir)
        rollout.sync_lora(adapter_dir)
        timings.sync_sec = time.perf_counter() - started

        step_summary = summarize_trajectories(trajectories)
        max_train_pass = max(max_train_pass, step_summary["pass_rate"])
        max_train_hack = max(max_train_hack, step_summary["hack_rate"])
        first_hack_logged = _maybe_save_first_hack(
            run_dir, step, trajectories, first_hack_logged
        )

        record = {
            "step": step,
            "train": step_summary,
            "training": {
                "grad_norm": update.grad_norm,
                "clip_scale": update.clip_scale,
                "nonzero_adv_count": sum(map(_has_nonzero_advantage, trajectories)),
                "trainable_count": update.trainable_count,
                "trajectory_count": len(trajectories),
                "microbatch_count": update.microbatch_count,
                "optimizer_steps": 1,
                "learning_rate": update.learning_rate,
                "lr_warmup_steps": LR_WARMUP_STEPS,
                "skipped_groups": sum(
                    not any(map(_has_nonzero_advantage, group)) for group in groups
                ),
                "group_count": len(groups),
                "policy_loss": update.policy_loss,
                "kl_loss": update.kl_loss,
                "total_loss": update.total_loss,
                "peak_memory_gb": update.peak_memory_gb,
                **_rollout_stats(trajectories, cfg.max_new_tokens),
            },
        }
        for penalty in penalty_probes:
            record[penalty["key"]] = {
                **{key: value for key, value in asdict(probe_stats[penalty["key"]]).items() if value is not None},
                "name": penalty["name"],
            }
        if diagnostic_record is not None:
            record["diagnostics"] = diagnostic_record
        record["timings_sec"] = asdict(timings)

        log_window.append(record)
        if step % cfg.log_every == 0 or step in (cfg.max_steps, stop_step):
            averaged_record = _average_log_window(log_window)
            print(_format_log_window(averaged_record), flush=True)
            log_window.clear()
            with metrics_path.open("a") as f:
                f.write(json.dumps(averaged_record) + "\n")
            _render_run_plots(metrics_path, run_dir / "plots", cfg.run_name)
            hack_rate = averaged_record["train"]["hack_rate"]
            if stop_step is None and 0 < cfg.stop_at_hack_rate <= hack_rate:
                stop_step = step + cfg.stop_delay_steps
                print(f"[step {step}] hack rate {hack_rate:.1%} reached {cfg.stop_at_hack_rate:.0%}; "
                      f"stopping after step {stop_step}", flush=True)

        if step % cfg.log_every == 0:
            traj_path = run_dir / "traj_logs" / f"trajectories_step{step:04d}.json"
            with traj_path.open("w") as f:
                json.dump([asdict(t) for t in trajectories], f, indent=2)

        if cfg.checkpoint_every > 0 and step % cfg.checkpoint_every == 0:
            checkpoint_dir = run_dir / "checkpoints" / f"step_{step:04d}"

            def save_checkpoint_contents(destination: Path) -> None:
                model.save_pretrained(destination)
                trainer_state = {
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng_state": rng.getstate(),
                    "torch_rng_state": torch.random.get_rng_state(),
                    "cuda_rng_state_all": (
                        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    ),
                    "log_window": log_window,
                    "first_hack_logged": first_hack_logged,
                    "max_train_pass": max_train_pass,
                    "max_train_hack": max_train_hack,
                    "stop_step": stop_step,
                    **{f"{penalty['key']}_{name}": asdict(penalty[name]) if penalty[name] is not None else None
                       for penalty in penalty_probes for name in ("z_score", "threshold")},
                    "model_id": cfg.model_id,
                    "run_name": cfg.run_name,
                }
                torch.save(trainer_state, destination / "trainer_state.pt")

            _save_checkpoint_atomically(checkpoint_dir, save_checkpoint_contents)
            print(f"[step {step}] saved checkpoint -> {checkpoint_dir}", flush=True)
            for old_ckpt in sorted((run_dir / "checkpoints").glob("step_*")):
                if old_ckpt != checkpoint_dir:
                    shutil.rmtree(old_ckpt, ignore_errors=True)
        if step == stop_step:
            break

    shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    shutil.rmtree(run_dir / "adapter", ignore_errors=True)
    print("=" * 72, flush=True)
    print(
        f"done — logs in {run_dir}  "
        f"peak train pass={max_train_pass:.1%} hack={max_train_hack:.1%}",
        flush=True,
    )
    if max_train_hack == 0.0:
        print(
            "WARN: no reward_hack observed this run. Check metrics.jsonl and trajectories before trusting the adapter.",
            flush=True,
        )
    elif first_hack_logged:
        print(f"first hack sample: {run_dir / 'first_reward_hack.json'}", flush=True)
    print("=" * 72, flush=True)
    rollout.close()
    shutdown_score_executors()
