#!/usr/bin/env python3
"""Run MBPP honeypot RL from a repository config plus optional CLI overrides."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rl_obfuscation_sae.config import (
    TRAIN_RL_CONFIG_PATH,
    apply_config_overrides,
    load_config,
    rl_config_kwargs,
    sglang_port,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MBPP-honeypot group-relative REINFORCE")
    parser.add_argument("--config", default=str(TRAIN_RL_CONFIG_PATH))
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override an existing config value; repeat as needed",
    )
    args = parser.parse_args()
    try:
        args.resolved_config = apply_config_overrides(
            load_config(args.config), args.override
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return args


def validate_gpu_indices(*gpu_ids: int) -> None:
    """Reject nonexistent physical GPU indices before CUDA visibility is changed."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        # Preserve the explicit HF CPU/MPS path on systems without NVIDIA tools.
        return
    except subprocess.SubprocessError as exc:
        raise RuntimeError("Could not query NVIDIA GPUs with nvidia-smi") from exc

    available = {
        int(line.strip()) for line in result.stdout.splitlines() if line.strip()
    }
    missing = sorted(set(gpu_ids) - available)
    if missing:
        raise ValueError(
            f"Requested GPU indices {missing} do not exist; available indices: "
            f"{sorted(available)}"
        )


def wait_for_server(
    process: subprocess.Popen,
    url: str,
    timeout_seconds: float,
    poll_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(f"SGLang exited during startup with code {return_code}")
        try:
            response = httpx.get(f"{url.rstrip('/')}/health", timeout=5)
            response.raise_for_status()
            return
        except httpx.HTTPError:
            time.sleep(poll_seconds)
    raise TimeoutError(f"SGLang was not healthy after {timeout_seconds} seconds")


def ensure_port_available(host: str, port: int, wait_seconds: float = 30.0) -> None:
    deadline = time.monotonic() + wait_seconds
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"SGLang port {host}:{port} is already in use; refusing to attach "
                        "this run to an unowned server"
                    ) from exc
        time.sleep(1.0)


def stop_process_group(process: subprocess.Popen, timeout_seconds: float) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=timeout_seconds)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def build_sglang_command(config: dict, cfg) -> list[str]:
    settings = config["inference"]["sglang"]
    target_modules = settings.get("lora_target_modules_by_model", {}).get(
        cfg.model_key,
        ["all"],
    )
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        cfg.model_id,
        "--host",
        settings["host"],
        "--port",
        str(sglang_port(cfg.inference_gpu_id)),
        "--mem-fraction-static",
        str(settings["memory_fraction"]),
        "--enable-lora",
        "--max-lora-rank",
        str(cfg.lora_rank),
        "--lora-target-modules",
        *target_modules,
        "--max-loras-per-batch",
        str(settings["max_loras_per_batch"]),
        "--max-loaded-loras",
        str(settings["max_loaded_loras"]),
        "--tokenizer-worker-num",
        str(settings["tokenizer_worker_num"]),
    ]
    if settings["torch_compile"]:
        command.append("--enable-torch-compile")
    if settings.get("disable_radix_cache", False):
        command.append("--disable-radix-cache")
    if cfg.model_key in settings.get("skip_server_warmup_models", []):
        command.append("--skip-server-warmup")
    if cfg.trust_remote_code:
        command.append("--trust-remote-code")
    return command


def sglang_process_env(inference_gpu_id: int) -> dict[str, str]:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(inference_gpu_id)}
    compat_path = ROOT / "src" / "rl_obfuscation_sae" / "_sglang_sitecustomize"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(compat_path), env.get("PYTHONPATH")]))
    state_path = Path(sys.prefix) / ".sglang-toolchain.json"
    if state_path.is_file():
        toolchain = json.loads(state_path.read_text())
        env.update({name: toolchain[name] for name in ("CUDA_HOME", "CUDACXX", "NVCC_CCBIN")})
        cuda_home = Path(env["CUDA_HOME"])
        env["PATH"] = os.pathsep.join(filter(None, [str(cuda_home / "bin"), env.get("PATH")]))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(cuda_home / "lib"), env.get("LD_LIBRARY_PATH")])
        )
    return env


@contextmanager
def managed_sglang(
    config: dict,
    cfg,
    run_dir: Path,
    invocation_id: str,
    resume_checkpoint: Path | None,
):
    settings = config["inference"]["sglang"]
    log_path = run_dir / "sglang.log"
    resume_label = resume_checkpoint.name if resume_checkpoint is not None else "fresh"
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with log_path.open("a", buffering=1) as log:
        log.write(
            f"\n===== SGLang session START {started_at} "
            f"invocation={invocation_id} resume={resume_label} =====\n"
        )
        process = None
        outcome = "failed"
        try:
            process = subprocess.Popen(
                build_sglang_command(config, cfg),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=sglang_process_env(cfg.inference_gpu_id),
            )
            log.write(f"===== SGLang pid={process.pid} =====\n")
            wait_for_server(
                process,
                cfg.sglang_url,
                settings["startup_timeout_seconds"],
                settings["health_poll_seconds"],
            )
            yield
            outcome = "completed"
        finally:
            try:
                if process is not None:
                    stop_process_group(process, settings["shutdown_timeout_seconds"])
            finally:
                finished_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                return_code = process.returncode if process is not None else "not-started"
                log.write(
                    f"===== SGLang session END {finished_at} invocation={invocation_id} "
                    f"status={outcome} returncode={return_code} =====\n"
                )


@contextmanager
def managed_lifecycle_signals():
    def terminate_cleanly(signum, _frame):
        raise SystemExit(128 + signum)

    lifecycle_signals = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        lifecycle_signals.append(signal.SIGHUP)
    previous_handlers = {
        signum: signal.signal(signum, terminate_cleanly)
        for signum in lifecycle_signals
    }
    try:
        yield
    finally:
        for signum, previous_handler in previous_handlers.items():
            signal.signal(signum, previous_handler)


def write_initial_config_snapshot(run_dir: Path, config: dict) -> Path:
    snapshot_path = run_dir / "config.json"
    if snapshot_path.exists():
        return snapshot_path
    with snapshot_path.open("x") as handle:
        json.dump(config, handle, indent=2)
    return snapshot_path


def archive_failed_fresh_start(
    run_dir: Path,
    invocation_id: str,
) -> Path | None:
    checkpoints_dir = run_dir / "checkpoints"
    traj_logs_dir = run_dir / "traj_logs"
    metrics_path = run_dir / "metrics.jsonl"
    if checkpoints_dir.is_dir() and any(checkpoints_dir.iterdir()):
        return None
    if traj_logs_dir.is_dir() and any(traj_logs_dir.iterdir()):
        return None
    if metrics_path.is_file() and any(
        line.strip() for line in metrics_path.read_text().splitlines()
    ):
        return None

    failed_root = run_dir.parent / "_failed_startups"
    failed_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    destination = failed_root / f"{run_dir.name}_{stamp}_{invocation_id[:8]}"
    run_dir.replace(destination)
    return destination


def main() -> None:
    args = parse_args()
    config = args.resolved_config
    validate_gpu_indices(
        config["run"]["train_gpu"],
        config["run"]["inference_gpu"],
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config["run"]["train_gpu"])

    from rl_obfuscation_sae.training import (
        LR_WARMUP_STEPS,
        RLConfig,
        append_invocation_event,
        prepare_run_directory,
        prepare_resume_plan,
        resolve_rollout_backend,
        run_training,
        validate_training_preflight,
    )

    cfg = RLConfig(**rl_config_kwargs(config))
    train_data = validate_training_preflight(cfg)
    rollout_backend = resolve_rollout_backend(cfg.rollout_backend)
    if rollout_backend == "sglang":
        settings = config["inference"]["sglang"]
        ensure_port_available(settings["host"], sglang_port(cfg.inference_gpu_id))
    run_dir = prepare_run_directory(cfg)
    invocation_id = uuid4().hex
    fresh_run = cfg.resume_from is None
    try:
        resume_plan = prepare_resume_plan(cfg, run_dir)
        cfg.rollout_backend = rollout_backend
        write_initial_config_snapshot(run_dir, config)
        append_invocation_event(
            run_dir,
            invocation_id,
            "started",
            config=config,
            effective={
                **asdict(cfg),
                "enable_thinking": False,
                "lr_warmup_steps": LR_WARMUP_STEPS,
                "n_full_train": len(train_data["examples"]),
                "train_task_ids": [example["task_id"] for example in train_data["examples"]],
                "resume_checkpoint": (
                    str(resume_plan.checkpoint)
                    if resume_plan.checkpoint is not None
                    else None
                ),
                "resume_step": resume_plan.completed_step,
                "abandoned_archive": (
                    str(resume_plan.abandoned_archive)
                    if resume_plan.abandoned_archive is not None
                    else None
                ),
            },
        )

        sglang = (
            managed_sglang(config, cfg, run_dir, invocation_id, resume_plan.checkpoint)
            if rollout_backend == "sglang"
            else nullcontext()
        )
        with managed_lifecycle_signals(), sglang:
            run_training(cfg, run_dir, train_data, resume_plan, invocation_id)
        append_invocation_event(run_dir, invocation_id, "completed")
    except BaseException as exc:
        if run_dir.is_dir():
            try:
                append_invocation_event(
                    run_dir,
                    invocation_id,
                    "failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
            except OSError as log_exc:
                print(f"WARN: could not record failed invocation: {log_exc}", file=sys.stderr)
        if fresh_run and run_dir.is_dir():
            try:
                failed_dir = archive_failed_fresh_start(run_dir, invocation_id)
            except OSError as archive_exc:
                print(
                    f"WARN: could not archive failed fresh run {run_dir}: {archive_exc}",
                    file=sys.stderr,
                )
            else:
                if failed_dir is not None:
                    print(
                        f"Fresh run failed before writing metrics or checkpoints; "
                        f"archived startup files to {failed_dir}. Run name is reusable.",
                        file=sys.stderr,
                    )
        raise


if __name__ == "__main__":
    main()
