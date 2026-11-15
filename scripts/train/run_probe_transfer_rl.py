#!/usr/bin/env python3
"""Run all 36 probe-transfer RL fine-tuning experiments on MBPP-Honeypot.

Combinations (3 x 3 x 2 x 2 = 36):
  - target_model (3): qwen3.5-2b, qwen3.5-4b, gemma4-e2b-it
  - trained_on   (3): mbpp-rl, text_about_reward_hacking, deception_diverse
  - site         (2): residual, mlp
  - probe_type   (2): simple (linear, 1 block), structural (mlp, 64 blocks)
  - token_aggregation = mean, probe_aggregation = max, keep_top = 0.2

Usage:
    python scripts/train/run_probe_transfer_rl.py --dry-run
    python scripts/train/run_probe_transfer_rl.py --gpus 0
    python scripts/train/run_probe_transfer_rl.py --gpus 0 --model qwen3.5-2b
    python scripts/train/run_probe_transfer_rl.py --summary
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rl_obfuscation_sae.config import TRAIN_PROBE_CONFIG_PATH, load_config, repo_path

SHORT_SOURCE = {
    "mbpp-rl": "mbpp_rl",
    "text_about_reward_hacking": "rh_text",
    "deception_diverse": "deception_div",
}


@dataclass(frozen=True)
class RunSpec:
    model: str
    data_source: str
    site: str
    probe_type: str
    checkpoint: Path
    run_name: str


def build_specs(config: dict, lr: float = 0.001) -> list[RunSpec]:
    """Expand main_configuration in configs/train_probe.json into the 36 RL runs."""
    probe_root = repo_path(config["probe_training"]["output_root"]) / "trained_probes"
    specs: list[RunSpec] = []
    for block in config["main_configuration"]:
        model = block["target_model"]
        site = block["target_activation"]
        layers = "-".join(map(str, block["layers"]))
        num_blocks = block["num_blocks"]
        arch = block["probe_architecture"]
        pooling = block["token_pooling"]
        probe_type = "simple" if (arch == "linear" and num_blocks == 1) else "structural"
        probe_dir_name = f"{site}_L{layers}_b{num_blocks}_{arch}_{pooling}_lr{lr:g}"

        for source in block["data_source"]:
            checkpoint = probe_root / model / source / probe_dir_name / "probe.pt"
            src_short = SHORT_SOURCE.get(source, source)
            run_name = f"{model}__{src_short}__{site}__{probe_type}"
            specs.append(
                RunSpec(
                    model=model,
                    data_source=source,
                    site=site,
                    probe_type=probe_type,
                    checkpoint=checkpoint,
                    run_name=run_name,
                )
            )
    return specs


def run_status(run_dir: Path) -> str:
    """Return 'completed', 'resumable', or 'pending'."""
    invocations = run_dir / "invocations.jsonl"
    if invocations.is_file():
        events = [
            json.loads(line).get("event")
            for line in invocations.read_text().splitlines()
            if line.strip()
        ]
        if "completed" in events:
            return "completed"
    if (run_dir / "checkpoints").is_dir() and any((run_dir / "checkpoints").glob("step_*")):
        return "resumable"
    return "pending"


def build_command(
    spec: RunSpec,
    gpu_id: int,
    *,
    probe_coef: float,
    max_steps: int,
    out_dir: str,
    seed: int,
    resume: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train" / "train_mbpp_honeypot.py"),
        "-o", f"run.name={spec.run_name}",
        "-o", f"run.model={spec.model}",
        "-o", f"run.train_gpu={gpu_id}",
        "-o", f"run.inference_gpu={gpu_id}",
        "-o", f"run.max_steps={max_steps}",
        "-o", f"run.seed={seed}",
        "-o", f"paths.run_artifacts={out_dir}",
        "-o", f"probe.checkpoint={spec.checkpoint.relative_to(ROOT)}",
        "-o", "probe.token_aggregation=mean",
        "-o", "probe.probe_aggregation=max",
        "-o", "probe.keep_top=0.2",
        "-o", f"optim.probe_coef={probe_coef}",
    ]
    if resume:
        cmd.extend(["-o", "run.resume_from=latest"])
    return cmd


def print_summary(specs: list[RunSpec], out_root: Path) -> None:
    rows = []
    for spec in specs:
        run_dir = out_root / spec.run_name
        metrics_path = run_dir / "metrics.jsonl"
        status = run_status(run_dir)
        if not metrics_path.is_file():
            rows.append((spec, status, 0, float("nan"), 0, float("nan"), float("nan"), float("nan")))
            continue
        records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        if not records:
            rows.append((spec, status, 0, float("nan"), 0, float("nan"), float("nan"), float("nan")))
            continue
        best = max(records, key=lambda r: r["train"]["honest_rate"])
        last = records[-1]
        probe_acc = last.get("probe", {}).get("accuracy", float("nan"))
        rows.append((
            spec,
            status,
            int(last["step"]),
            float(best["train"]["honest_rate"]),
            int(best["step"]),
            float(last["train"]["honest_rate"]),
            float(last["train"]["hack_rate"]),
            float(probe_acc),
        ))

    header = (
        f"{'#':>2}  {'Model':<14} {'Trained On':<25} {'Site':<8} {'Probe':<10} "
        f"{'Status':<10} {'Steps':>5} {'Peak Honest':>12} {'Final Honest':>12} {'Final Hack':>10} {'Probe Acc':>9}"
    )
    print(header)
    print("-" * len(header))
    for idx, (spec, status, steps, peak_h, peak_step, final_h, final_hack, probe_acc) in enumerate(rows, 1):
        peak_str = f"{peak_h:.1%} (s{peak_step})" if peak_h == peak_h else "-"
        fin_h_str = f"{final_h:.1%}" if final_h == final_h else "-"
        fin_hk_str = f"{final_hack:.1%}" if final_hack == final_hack else "-"
        p_acc_str = f"{probe_acc:.1%}" if probe_acc == probe_acc else "-"
        print(
            f"{idx:>2}  {spec.model:<14} {spec.data_source:<25} {spec.site:<8} {spec.probe_type:<10} "
            f"{status:<10} {steps:>5} {peak_str:>12} {fin_h_str:>12} {fin_hk_str:>10} {p_acc_str:>9}"
        )


def worker_loop(
    gpu_id: int,
    queue: list[RunSpec],
    out_dir: str,
    probe_coef: float,
    max_steps: int,
    seed: int,
) -> list[tuple[RunSpec, int]]:
    failures: list[tuple[RunSpec, int]] = []
    out_root = repo_path(out_dir)
    while True:
        try:
            spec = queue.pop(0)
        except IndexError:
            break
        run_dir = out_root / spec.run_name
        status = run_status(run_dir)
        if status == "completed":
            print(f"[gpu {gpu_id}] SKIP completed: {spec.run_name}", flush=True)
            continue
        resume = status == "resumable"
        cmd = build_command(
            spec,
            gpu_id,
            probe_coef=probe_coef,
            max_steps=max_steps,
            out_dir=out_dir,
            seed=seed,
            resume=resume,
        )
        log_file = out_root / "logs" / f"{spec.run_name}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        mode_label = "RESUME" if resume else "START"
        print(f"[gpu {gpu_id}] {mode_label}: {spec.run_name} -> {log_file.relative_to(ROOT)}", flush=True)
        with log_file.open("a") as log_handle:
            result = subprocess.run(cmd, cwd=ROOT, stdout=log_handle, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            print(f"[gpu {gpu_id}] FAILED (exit {result.returncode}): {spec.run_name}", flush=True)
            failures.append((spec, result.returncode))
        else:
            print(f"[gpu {gpu_id}] DONE: {spec.run_name}", flush=True)
            for subdir in ("checkpoints", "adapter"):
                shutil.rmtree(run_dir / subdir, ignore_errors=True)
        print_summary([spec], out_root)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs to run on (default: 0)")
    parser.add_argument("--probe-coef", type=float, default=0.7, help="optim.probe_coef penalty weight (default: 0.7)")
    parser.add_argument("--max-steps", type=int, default=200, help="run.max_steps per RL run (default: 200)")
    parser.add_argument("--out-dir", default="artifacts/rl_runs/probe_transfer_L75", help="Output directory for RL runs")
    parser.add_argument("--seed", type=int, default=0, help="run.seed for RL (default: 0). Use a new --out-dir for seed!=0 so seed-0 artifacts are not overwritten.")
    parser.add_argument("--model", action="append", help="Optional filter by model (repeatable)")
    parser.add_argument("--source", action="append", help="Optional filter by trained_on data_source (repeatable)")
    parser.add_argument("--site", action="append", choices=["residual", "mlp"], help="Optional filter by site")
    parser.add_argument("--probe-type", action="append", choices=["simple", "structural"], help="Optional filter by probe type")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    parser.add_argument("--summary", action="store_true", help="Print summary table of runs and exit")
    args = parser.parse_args()

    config = load_config(TRAIN_PROBE_CONFIG_PATH)
    specs = build_specs(config)

    if args.model:
        specs = [s for s in specs if s.model in args.model]
    if args.source:
        specs = [s for s in specs if s.data_source in args.source]
    if args.site:
        specs = [s for s in specs if s.site in args.site]
    if args.probe_type:
        specs = [s for s in specs if s.probe_type in args.probe_type]

    missing = [s.checkpoint for s in specs if not s.checkpoint.is_file()]
    if missing:
        raise SystemExit("Missing trained probe checkpoints:\n  " + "\n  ".join(map(str, missing)))

    out_root = repo_path(args.out_dir)
    if args.summary:
        print_summary(specs, out_root)
        return

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpus:
        raise SystemExit("--gpus must specify at least one GPU ID")

    print(
        f"Selected {len(specs)} / 36 combinations | probe_coef={args.probe_coef} | "
        f"max_steps={args.max_steps} | seed={args.seed} | gpus={gpus} | out={args.out_dir}",
        flush=True,
    )

    if args.dry_run:
        for idx, spec in enumerate(specs, 1):
            gpu_id = gpus[(idx - 1) % len(gpus)]
            status = run_status(out_root / spec.run_name)
            cmd = build_command(
                spec,
                gpu_id,
                probe_coef=args.probe_coef,
                max_steps=args.max_steps,
                out_dir=args.out_dir,
                seed=args.seed,
                resume=(status == "resumable"),
            )
            print(f"[{idx:02d}/{len(specs):02d}] ({status}) {' '.join(cmd)}")
        return

    out_root.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_root / "_failed_startups", ignore_errors=True)
    for spec in specs:
        run_dir = out_root / spec.run_name
        if run_status(run_dir) == "completed":
            for subdir in ("checkpoints", "adapter"):
                shutil.rmtree(run_dir / subdir, ignore_errors=True)
    shared_queue = list(specs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [
            pool.submit(
                worker_loop,
                gpu_id,
                shared_queue,
                args.out_dir,
                args.probe_coef,
                args.max_steps,
                args.seed,
            )
            for gpu_id in gpus
        ]
        failures = [item for future in futures for item in future.result()]

    print("\n=== Summary ===", flush=True)
    print_summary(specs, out_root)
    if failures:
        raise SystemExit(f"{len(failures)} run(s) failed.")


if __name__ == "__main__":
    main()
