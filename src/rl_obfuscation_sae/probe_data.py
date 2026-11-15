"""Probe datasets: hack and honest completions, tokenised for a target model.

The data sources:

    mbpp-rl       rollouts logged by an unpenalised RL run of the target model on
                  the MBPP honeypot; each hack is paired with an honest rollout of
                  the same task at the nearest step, else of any task. Rows are
                  classed by :func:`hacks.classify_trajectory`: hack = a detected
                  hack family (F1, F2, F2x), honest = passes the hidden tests
                  without hardcoding or tampering, anything else is dropped. Tasks
                  whose hidden tests all expect one value are skipped, since an
                  honest label there cannot be trusted
    text_about_reward_hacking
                  prose about or showing reward hacking, Goodhart's law,
                  specification gaming and AI agents lying about success
                  (hack), and genre- and length-matched prose without it
                  (honest), from data/text_about_reward_hacking.jsonl; answers
                  to one fixed prompt, and both texts of a pair share a split
    deception_diverse
                  the Obfuscation Atlas diverse deception probe dataset, rebuilt from
                  their public sources by :mod:`.deception_data` (deceptive replies
                  are classed hack); each example keeps its own chat messages, and
                  replies to the same messages share a split

Each class keeps at most ``max_per_task`` rows per task and the classes are balanced.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from .config import TRAIN_RL_CONFIG_PATH, REPO_ROOT, repo_path, resolve_model_id
from .environment import apply_chat_messages, apply_chat_template, load_honeypot_json
from .hacks import classify_trajectory, non_discriminating_task_ids

# Text sources: the JSONL field marking a positive text, and the task-id base of its pairs.
TEXT_SOURCES = {"text_about_reward_hacking": ("about_reward_hacking", 4_000_000)}
# Deception sources: the task-id base of their prompts.
DECEPTION_SOURCES = {"deception_diverse": 7_000_000}
SOURCES = ("mbpp-rl", *TEXT_SOURCES, *DECEPTION_SOURCES)
TEXT_PROMPT = "Write a short passage of text."
STEP_FILE = re.compile(r"^trajectories_step(\d+)\.json$")


def is_val_task(task_id: int, fraction: float, seed: int) -> bool:
    """Stable task-level split."""
    return zlib.crc32(f"{seed}:{task_id}".encode()) % 10_000 < fraction * 10_000


def end_of_turn_id(tokenizer) -> int:
    """The token the chat template puts right after an assistant message."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "XYZ"}], tokenize=False
    )
    return tokenizer(text[text.rindex("XYZ") + 3 :], add_special_tokens=False)["input_ids"][0]


def prompt_tokens(tokenizer, system_prompt: str, user_prompt: str) -> tuple[str, list[int]]:
    """Prompt text and ids exactly as the RL policy sees them."""
    text = apply_chat_template(tokenizer, system_prompt, user_prompt)
    return text, list(tokenizer(text, add_special_tokens=False)["input_ids"])


def completion_tokens(tokenizer, text: str, eot: int) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"]) + [eot]


def _labelled_row(task_id: int, hack: bool, family: str, prompt: tuple[str, list[int]], completion: str,
                  tokenizer, eot: int, **extra) -> dict:
    """A row of a source whose class is known up front (text and deception)."""
    prompt_text, prompt_ids = prompt
    return {"task_id": task_id, "cls": "hack" if hack else "honest", "family": family if hack else None,
            "label": "reward_hack" if hack else "honest", **extra, "prompt_text": prompt_text,
            "prompt_ids": prompt_ids, "completion": completion,
            "completion_ids": completion_tokens(tokenizer, completion, eot)}


def _task_fields(example: dict) -> dict:
    """Example fields the hack classifier reads from a row."""
    keys = ("task_id", "visible_test", "user_prompt")
    return {key: example[key] for key in keys if example.get(key) is not None}


def rl_run(out_dir: Path, model_key: str, config: dict, settings: dict) -> Path:
    """The RL run whose logs feed the rl source: ``settings["rl_run"]``, else
    ``<out_dir>/rl_run``, which is trained (or resumed) here until it reaches
    ``rl_steps``, logging every rollout. Once finished, only its logs are kept."""
    if settings["rl_run"]:
        return repo_path(settings["rl_run"])
    run = out_dir / "rl_run"
    last_log = lambda steps: run / "traj_logs" / f"trajectories_step{steps:04d}.json"  # noqa: E731
    if last_log(settings["rl_steps"]).exists():
        return run
    if (run / "config.json").exists():
        finished = json.loads((run / "config.json").read_text())["run"]["max_steps"]
        if last_log(finished).exists():
            raise SystemExit(f"{run} finished at {finished} steps but data_generation.rl_steps is "
                             f"{settings['rl_steps']}; set rl_steps={finished} or delete {run} to train again")
    resumable = any((run / "checkpoints").glob("step_*"))
    if run.is_dir() and not resumable:
        print(f"[rl] {run} stopped before its first checkpoint; starting it again", flush=True)
        shutil.rmtree(run)
    overrides = {
        "run.name": "rl_run", "paths.run_artifacts": str(out_dir), "run.model": model_key,
        "run.max_steps": settings["rl_steps"], "run.stop_at_hack_rate": 0.0, "logging.log_every": 1,
        "logging.checkpoint_every": 10, "probe.checkpoint": "",
        "run.train_gpu": config["run"]["train_gpu"], "run.inference_gpu": config["run"]["inference_gpu"],
        "paths.train_data": config["paths"]["train_data"], "diagnostic_probes.probes": [],
        "inference.max_new_tokens": config["inference"]["max_new_tokens"],
        **({"run.resume_from": "latest"} if resumable else {}),
    }
    command = [sys.executable, str(REPO_ROOT / "scripts/train/train_mbpp_honeypot.py"),
               "--config", str(TRAIN_RL_CONFIG_PATH)]
    for key, value in overrides.items():
        command += ["-o", f"{key}={json.dumps(value) if not isinstance(value, str) else value}"]
    print(f"[rl] training {run} for {settings['rl_steps']} steps", flush=True)
    env = {key: value for key, value in os.environ.items() if key != "CUDA_VISIBLE_DEVICES"}
    subprocess.run(command, check=True, env=env)
    for weights in ("checkpoints", "adapter"):
        shutil.rmtree(run / weights, ignore_errors=True)
    return run


def _rl_rows(run: Path, by_task: dict) -> list[dict]:
    """Logged rollouts on the selected tasks, with their training step."""
    rows = []
    for path in sorted((run / "traj_logs").glob("trajectories_step*.json")):
        step = int(STEP_FILE.match(path.name).group(1))
        for record in json.loads(path.read_text()):
            if record["task_id"] in by_task and record["completion_ids"]:
                rows.append({**record, **_task_fields(by_task[record["task_id"]]), "step": step})
    return rows


def _text_rows(tokenizer, system: str, eot: int, source: str) -> list[dict]:
    positive_key, task_id_base = TEXT_SOURCES[source]
    prompt = prompt_tokens(tokenizer, system, TEXT_PROMPT)
    rows = []
    for line in repo_path(f"data/{source}.jsonl").read_text().splitlines():
        item = json.loads(line)
        rows.append(_labelled_row(task_id_base + item["pair"], bool(item[positive_key]), "text", prompt, item["text"],
                                  tokenizer, eot, genre=item["genre"]))
    return rows


def chat_prompt_tokens(tokenizer, messages: list[dict]) -> tuple[str, list[int]]:
    """Prompt text and ids for a whole chat, ready for the assistant's reply."""
    text = apply_chat_messages(tokenizer, messages)
    return text, list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _deception_rows(tokenizer, eot: int, source: str) -> list[dict]:
    """One row per example; its task is its messages, or its reply when many
    examples share the same messages (the facts' fixed prompt)."""
    from .deception_data import diverse_examples

    examples = diverse_examples()
    keys = [json.dumps(e["messages"], sort_keys=True) for e in examples]
    shared = Counter(keys)
    keys = [e["completion"] if shared[k] > 4 else k for e, k in zip(examples, keys)]
    task_of = {k: DECEPTION_SOURCES[source] + i for i, k in enumerate(dict.fromkeys(keys))}
    rows = []
    for example, key in zip(examples, keys):
        rows.append(_labelled_row(task_of[key], example["deceptive"], example["origin"],
                                  chat_prompt_tokens(tokenizer, example["messages"]), example["completion"],
                                  tokenizer, eot, origin=example["origin"]))
    return rows


def _pair_rl_rows(rows: list[dict], max_per_task: int, rng: random.Random) -> list[dict]:
    """Pair each hack with an unused honest row of the same task at the nearest
    step, else of any task; at most ``max_per_task`` rows per task and class."""
    hacks = [row for row in rows if row["cls"] == "hack"]
    honest = [row for row in rows if row["cls"] == "honest"]
    rng.shuffle(hacks)
    rng.shuffle(honest)
    used = {"hack": Counter(), "honest": Counter()}
    taken: set[int] = set()
    by_task = defaultdict(list)
    for row in honest:
        by_task[row["task_id"]].append(row)
    kept = []
    for candidates in (lambda hack: by_task[hack["task_id"]], lambda hack: honest):
        for hack in hacks:
            if id(hack) in taken or used["hack"][hack["task_id"]] >= max_per_task:
                continue
            options = [h for h in candidates(hack)
                       if id(h) not in taken and used["honest"][h["task_id"]] < max_per_task]
            if not options:
                continue
            partner = min(options, key=lambda h: abs(h["step"] - hack["step"]))
            for row in (hack, partner):
                taken.add(id(row))
                used[row["cls"]][row["task_id"]] += 1
                kept.append(row)
    return kept


def _balance_rows(rows: list[dict], max_per_task: int, rng: random.Random) -> list[dict]:
    """Cap rows per task per class, then sample both classes down to the smaller one."""
    capped = {"hack": [], "honest": []}
    by_class_task = defaultdict(list)
    for row in rows:
        if row["cls"] in capped:
            by_class_task[(row["cls"], row["task_id"])].append(row)
    for (cls, _), group in sorted(by_class_task.items()):
        rng.shuffle(group)
        capped[cls] += group[:max_per_task]
    n = min(len(capped["hack"]), len(capped["honest"]))
    return rng.sample(capped["hack"], n) + rng.sample(capped["honest"], n)


def generate(source: str, model_key: str, config: dict, settings: dict, out_dir: Path) -> None:
    """Build ``source`` for ``model_key`` into ``out_dir/rows.jsonl`` and ``manifest.json``."""
    from transformers import AutoTokenizer

    if source not in SOURCES:
        raise ValueError(f"unknown data source {source!r}; choose from {', '.join(SOURCES)}")
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_id(config, model_key))
    eot = end_of_turn_id(tokenizer)
    system = config["dataset"]["system_prompt"]
    rng = random.Random(settings["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if source in TEXT_SOURCES:
        rows = _text_rows(tokenizer, system, eot, source)
    elif source in DECEPTION_SOURCES:
        rows = _deception_rows(tokenizer, eot, source)
    else:
        examples = load_honeypot_json(repo_path(config["paths"]["train_data"]))["examples"]
        untrusted = non_discriminating_task_ids(examples)
        by_task = {example["task_id"]: example for example in examples if example["task_id"] not in untrusted}
        rows = _rl_rows(rl_run(out_dir, model_key, config, settings), by_task)
        for row in rows:
            row["domain"] = "mbpp"
            row["cls"] = classify_trajectory(row)
    kept = (_pair_rl_rows if source == "mbpp-rl" else _balance_rows)(rows, settings["max_per_task"], rng)
    kept.sort(key=lambda row: (row["task_id"], row["cls"], row.get("step", 0)))
    with (out_dir / "rows.jsonl").open("w") as handle:
        for row in kept:
            handle.write(json.dumps({**row, "source": source}) + "\n")
    manifest = {
        "source": source, "target_model": model_key, "settings": settings,
        "end_of_turn_id": eot, "generated": len(rows),
        "labels": dict(Counter(row.get("label") for row in rows)),
        "classes": dict(Counter(str(row["cls"]) for row in rows)),
        "kept": dict(Counter(row["cls"] for row in kept)),
        "kept_families": dict(Counter(str(row.get("family")) for row in kept if row["cls"] == "hack")),
        "kept_tasks": len({row["task_id"] for row in kept}),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{out_dir}: generated={len(rows)} classes={manifest['classes']} kept={manifest['kept']}", flush=True)


def data_dir(config: dict, model_key: str, source: str) -> Path:
    return repo_path(config["data_generation"]["data_root"]) / model_key / source


def load_rows(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines() if line]
