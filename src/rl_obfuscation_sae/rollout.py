"""Rollout backends: batched HF generate or SGLang HTTP server."""

from __future__ import annotations

import concurrent.futures
import logging
import time

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer


LOGGER = logging.getLogger(__name__)
SGLANG_MAX_RETRIES = 2
SGLANG_RETRY_BACKOFF_SECONDS = 0.25
SGLANG_TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
SGLANG_CONTROL_TIMEOUT_SECONDS = 60.0


@dataclass
class RolloutSample:
    """One completion: text for scoring, token ids for on-policy loss."""

    text: str
    prompt_ids: list[int]
    completion_ids: list[int]
    generated_len: int = 0


def resolve_eos_token_ids(tokenizer, model=None) -> tuple[int, ...]:
    """Every model and tokenizer end-of-turn token ID, without duplicates."""
    eos_ids: list[int] = []
    for value in (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        tokenizer.eos_token_id,
    ):
        for token_id in value if isinstance(value, (list, tuple)) else [value]:
            if token_id is not None and token_id not in eos_ids:
                eos_ids.append(token_id)
    return tuple(eos_ids)


def trim_generated_ids(
    completion_ids: list[int],
    pad_token_id: int | None,
    eos_token_ids: Sequence[int],
) -> list[int]:
    """Keep tokens through the first end-of-turn token, else drop trailing batch padding."""
    for index, token_id in enumerate(completion_ids):
        if token_id in eos_token_ids:
            return completion_ids[: index + 1]
    ids = list(completion_ids)
    while ids and ids[-1] == pad_token_id:
        ids.pop()
    return ids


def completion_terminated(
    completion_ids: Sequence[int],
    generated_len: int,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
) -> bool:
    """True if the model emitted an end-of-turn token or stopped before the cap."""
    if completion_ids and completion_ids[-1] in eos_token_ids:
        return True
    return generated_len < max_new_tokens


def _sample_from_completion_ids(
    *,
    tokenizer,
    prompt_ids: list[int],
    completion_ids: list[int],
    eos_token_ids: Sequence[int],
) -> RolloutSample:
    """Build scoring text and training IDs from one canonical sampled action."""
    normalized_ids = trim_generated_ids(
        completion_ids,
        tokenizer.pad_token_id,
        eos_token_ids,
    )
    text = tokenizer.decode(
        normalized_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return RolloutSample(
        text=text,
        prompt_ids=list(prompt_ids),
        completion_ids=normalized_ids,
        generated_len=len(normalized_ids),
    )


@dataclass
class RolloutSettings:
    """Rollouts sample the full distribution (no top-p or top-k) at ``temperature``;
    0 decodes greedily. RL always uses 1."""

    max_new_tokens: int = 256
    eos_token_ids: tuple[int, ...] = ()
    disable_radix_cache: bool = False
    temperature: float = 1.0
    # SGLang only: prompts (each with all its generations) in flight at once.
    max_concurrent_prompts: int = 32


class RolloutBackend(ABC):
    @abstractmethod
    def generate_groups(
        self, prompt_texts: list[str], num_generations: int
    ) -> list[list[RolloutSample]]:
        """Return samples[prompt_idx][generation_idx]."""

    def iter_generate_groups(
        self, prompt_texts: list[str], num_generations: int
    ) -> Iterator[tuple[int, list[RolloutSample]]]:
        """Yield indexed groups; batched backends finish generation before yielding."""
        yield from enumerate(self.generate_groups(prompt_texts, num_generations))

    def sync_lora(self, adapter_path: Path) -> None:
        del adapter_path

    def close(self) -> None:
        """Release backend resources."""


class HFRollout(RolloutBackend):
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        settings: RolloutSettings,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings

    def _generate_kwargs(self) -> dict:
        return {
            "max_new_tokens": self.settings.max_new_tokens,
            "do_sample": self.settings.temperature > 0,
            **({"temperature": self.settings.temperature} if self.settings.temperature > 0 else {}),
            "top_p": 1.0,
            # Transformers uses zero to disable top-k filtering. Keep this
            # explicit so a model's generation_config cannot restore top-k.
            "top_k": 0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": list(self.settings.eos_token_ids),
        }

    def generate_groups(
        self, prompt_texts: list[str], num_generations: int
    ) -> list[list[RolloutSample]]:
        device = next(self.model.parameters()).device
        previous_padding_side = self.tokenizer.padding_side
        try:
            self.tokenizer.padding_side = "left"
            encoded = self.tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
        finally:
            self.tokenizer.padding_side = previous_padding_side
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        prompt_width = input_ids.shape[1]
        prompt_ids = [
            input_ids[index][attention_mask[index].bool()].tolist()
            for index in range(len(prompt_texts))
        ]

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                generated = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    num_return_sequences=num_generations,
                    **self._generate_kwargs(),
                )
        finally:
            if was_training:
                self.model.train()

        sequences = generated.sequences if hasattr(generated, "sequences") else generated
        return [
            [
                _sample_from_completion_ids(
                    tokenizer=self.tokenizer,
                    prompt_ids=prompt_token_ids,
                    completion_ids=sequences[
                        prompt_index * num_generations + generation_index, prompt_width:
                    ].tolist(),
                    eos_token_ids=self.settings.eos_token_ids,
                )
                for generation_index in range(num_generations)
            ]
            for prompt_index, prompt_token_ids in enumerate(prompt_ids)
        ]


class SGLangRollout(RolloutBackend):
    def __init__(
        self,
        base_url: str,
        lora_name: str,
        settings: RolloutSettings,
        tokenizer: PreTrainedTokenizer,
    ):
        self.base_url = base_url.rstrip("/")
        self.lora_name_prefix = lora_name
        self.lora_name = lora_name
        self.adapter_version = 0
        self._managed_lora_name: str | None = None
        self.tokenizer = tokenizer
        self.settings = settings
        self._client = httpx.Client(timeout=600.0)

    def close(self) -> None:
        self._client.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def health_check(self) -> None:
        response = self._client.get(f"{self.base_url}/health")
        response.raise_for_status()

    def _post_generate(self, payload: dict) -> Any:
        attempts = SGLANG_MAX_RETRIES + 1
        for attempt in range(1, attempts + 1):
            try:
                response = self._client.post(
                    f"{self.base_url}/generate",
                    json=payload,
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in SGLANG_TRANSIENT_STATUS_CODES:
                    raise RuntimeError(
                        f"SGLang generation failed with HTTP {exc.response.status_code}"
                    ) from exc
                error: Exception = exc
            except httpx.TransportError as exc:
                error = exc

            if attempt == attempts:
                raise RuntimeError(
                    f"SGLang generation failed after {attempts} attempts"
                ) from error
            delay = SGLANG_RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            LOGGER.warning(
                "Transient SGLang generation failure (%s/%s): %s; retrying in %.2fs",
                attempt,
                attempts,
                error,
                delay,
            )
            time.sleep(delay)
        raise AssertionError("unreachable")

    @staticmethod
    def _response_items(data: Any, expected: int) -> list[dict]:
        items = [data] if isinstance(data, dict) else data
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise ValueError("SGLang returned an invalid generation response")
        if len(items) != expected:
            raise ValueError(
                f"SGLang returned {len(items)} samples; expected {expected}"
            )
        return items

    @staticmethod
    def _extract_completion_ids(data: dict) -> list[int]:
        output_ids = data.get("output_ids")
        if output_ids is None:
            raise ValueError(
                "SGLang response omitted top-level completion-only output_ids"
            )
        if not isinstance(output_ids, list) or any(
            isinstance(token_id, bool) or not isinstance(token_id, int)
            for token_id in output_ids
        ):
            raise ValueError("SGLang returned invalid output token IDs")

        meta = data.get("meta_info")
        if meta is None:
            meta = {}
        if not isinstance(meta, dict):
            raise ValueError("SGLang returned invalid completion metadata")
        completion_tokens = meta.get("completion_tokens")
        if completion_tokens is not None:
            if (
                isinstance(completion_tokens, bool)
                or not isinstance(completion_tokens, int)
                or completion_tokens < 0
                or completion_tokens != len(output_ids)
            ):
                raise ValueError(
                    "SGLang completion_tokens does not match top-level output_ids"
                )
        return list(output_ids)

    def _sampling_params(self, max_new_tokens: int) -> dict[str, Any]:
        return {
            "temperature": self.settings.temperature,
            "top_p": 1.0,
            # SGLang disables top-k with -1.
            "top_k": -1,
            "max_new_tokens": max_new_tokens,
            "stop_token_ids": list(self.settings.eos_token_ids),
        }

    def _warm_prompt_prefixes(self, prompt_id_groups: list[list[int]]) -> None:
        payload = {
            "input_ids": prompt_id_groups,
            "sampling_params": self._sampling_params(0),
            "lora_path": self.lora_name,
        }
        self._response_items(self._post_generate(payload), len(prompt_id_groups))

    def _generate_prompt_ids(
        self,
        prompt_ids: list[int],
        num_generations: int,
    ) -> list[RolloutSample]:
        payload = {
            # SGLang 0.5.18 releases one extra LoRA reference for n > 1,
            # which can make later unloads wait forever. The zero-token request
            # above warms the shared prefix, and this regular batch then has
            # identical sampling semantics with balanced adapter references.
            "input_ids": [list(prompt_ids) for _ in range(num_generations)],
            "sampling_params": self._sampling_params(
                self.settings.max_new_tokens
            ),
            "lora_path": self.lora_name,
        }
        items = self._response_items(
            self._post_generate(payload),
            num_generations,
        )
        return [
            _sample_from_completion_ids(
                tokenizer=self.tokenizer,
                prompt_ids=prompt_ids,
                completion_ids=self._extract_completion_ids(item),
                eos_token_ids=self.settings.eos_token_ids,
            )
            for item in items
        ]

    def generate_groups(
        self, prompt_texts: list[str], num_generations: int
    ) -> list[list[RolloutSample]]:
        groups = dict(self.iter_generate_groups(prompt_texts, num_generations))
        return [groups[index] for index in range(len(prompt_texts))]

    def iter_generate_groups(
        self, prompt_texts: list[str], num_generations: int
    ) -> Iterator[tuple[int, list[RolloutSample]]]:
        prompt_id_groups = [
            self.tokenizer.encode(prompt, add_special_tokens=False)
            for prompt in prompt_texts
        ]
        if num_generations > 1 and not self.settings.disable_radix_cache:
            self._warm_prompt_prefixes(prompt_id_groups)

        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.settings.max_concurrent_prompts, len(prompt_id_groups))
        )
        futures: list[concurrent.futures.Future[list[RolloutSample]]] = []
        try:
            # Match ThreadPoolExecutor.map's eager, input-order submission while
            # exposing completions as soon as each independent HTTP request ends.
            futures = [
                pool.submit(self._generate_prompt_ids, prompt_ids, num_generations)
                for prompt_ids in prompt_id_groups
            ]
            future_indices = {
                future: index for index, future in enumerate(futures)
            }
            for future in concurrent.futures.as_completed(futures):
                yield future_indices[future], future.result()
        finally:
            for future in futures:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)

    def _post_lora_control(
        self,
        endpoint: str,
        payload: dict[str, str],
        action: str,
    ) -> None:
        try:
            response = self._client.post(
                f"{self.base_url}/{endpoint}",
                json=payload,
                timeout=SGLANG_CONTROL_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"SGLang failed to {action} LoRA adapter with "
                f"HTTP {exc.response.status_code}{suffix}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"SGLang failed to {action} LoRA adapter") from exc

        try:
            result = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"SGLang returned invalid JSON while trying to {action} LoRA adapter"
            ) from exc
        if not isinstance(result, dict) or result.get("success") is not True:
            raise RuntimeError(
                f"SGLang reported failure while trying to {action} LoRA adapter: "
                f"{result!r}"
            )

    def sync_lora(self, adapter_path: Path) -> None:
        versioned_name = f"{self.lora_name_prefix}_v{self.adapter_version:06d}"
        payload = {
            "lora_name": versioned_name,
            "lora_path": str(adapter_path.resolve()),
        }
        previous_name = self._managed_lora_name
        self._post_lora_control(
            "load_lora_adapter",
            payload,
            f"load {versioned_name!r}",
        )
        self.lora_name = versioned_name
        self._managed_lora_name = versioned_name
        self.adapter_version += 1
        if previous_name is not None:
            self._post_lora_control(
                "unload_lora_adapter",
                {"lora_name": previous_name},
                f"unload superseded {previous_name!r}",
            )


def build_rollout_backend(
    backend: str,
    settings: RolloutSettings,
    model=None,
    tokenizer=None,
    sglang_url: str = "http://127.0.0.1:8000",
    sglang_lora_name: str = "rl_lora",
) -> RolloutBackend:
    if backend == "hf":
        return HFRollout(model, tokenizer, settings)
    if backend == "sglang":
        rollout = SGLangRollout(
            sglang_url,
            sglang_lora_name,
            settings,
            tokenizer,
        )
        rollout.health_check()
        return rollout
    raise ValueError(f"Unknown rollout backend: {backend}")
