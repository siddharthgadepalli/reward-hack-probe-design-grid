from __future__ import annotations

import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rl_obfuscation_sae.rollout import (
    HFRollout,
    RolloutSample,
    SGLANG_CONTROL_TIMEOUT_SECONDS,
    RolloutSettings,
    SGLangRollout,
    completion_terminated,
)

EOS = (2,)


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [len(text)]

    def decode(self, token_ids, **_kwargs) -> str:
        return ",".join(str(token_id) for token_id in token_ids)


class _Response:
    def __init__(self, data, error: Exception | None = None):
        self._data = data
        self._error = error

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def json(self):
        return self._data


class _TrackingClient:
    def __init__(self):
        self.calls: list[tuple[str, dict, float | None]] = []
        self.loaded: set[str] = set()
        self.max_loaded = 0

    def post(self, url: str, json: dict, timeout: float | None = None):
        self.calls.append((url.rsplit("/", 1)[-1], json, timeout))
        endpoint = self.calls[-1][0]
        if endpoint == "load_lora_adapter":
            self.loaded.add(json["lora_name"])
            self.max_loaded = max(self.max_loaded, len(self.loaded))
            return _Response({"success": True, "message": "loaded"})
        if endpoint == "unload_lora_adapter":
            self.loaded.remove(json["lora_name"])
            return _Response({"success": True, "message": "unloaded"})
        raise AssertionError(f"unexpected endpoint: {endpoint}")

    def close(self) -> None:
        pass


def _rollout(client, *, disable_radix_cache: bool = False) -> SGLangRollout:
    with patch("rl_obfuscation_sae.rollout.httpx.Client", return_value=client):
        return SGLangRollout(
            "http://127.0.0.1:8000",
            "rl_lora",
            RolloutSettings(
                max_new_tokens=8,
                eos_token_ids=EOS,
                disable_radix_cache=disable_radix_cache,
            ),
            _Tokenizer(),
        )


class CompletionTerminationTests(unittest.TestCase):
    def test_only_eos_or_early_stop_counts_as_terminated(self):
        eos = (2,)
        self.assertTrue(completion_terminated([5, 6, 2], 3, 8, eos))
        self.assertTrue(completion_terminated([5, 6], 2, 8, eos))
        # Hitting the cap without an end-of-turn token is not terminated, even
        # when the text happens to contain a closed code fence.
        self.assertFalse(completion_terminated([5] * 8, 8, 8, eos))
        self.assertFalse(completion_terminated([], 0, 0, eos))


class SGLangRolloutTests(unittest.TestCase):
    def test_indexed_groups_arrive_early_but_generate_groups_restores_order(self):
        rollout = _rollout(_TrackingClient(), disable_radix_cache=True)
        self.addCleanup(rollout.close)
        delays = {1: 0.06, 4: 0.01, 2: 0.03}

        def generate(prompt_ids, num_generations):
            time.sleep(delays[prompt_ids[0]])
            return [
                RolloutSample(
                    text=f"{prompt_ids[0]}-{index}",
                    prompt_ids=prompt_ids,
                    completion_ids=[prompt_ids[0], index],
                    generated_len=2,
                )
                for index in range(num_generations)
            ]

        with patch.object(rollout, "_generate_prompt_ids", side_effect=generate):
            indexed = list(rollout.iter_generate_groups(["a", "four", "xx"], 2))
            ordered = rollout.generate_groups(["a", "four", "xx"], 2)

        self.assertEqual([index for index, _group in indexed], [1, 2, 0])
        self.assertEqual([group[0].text for group in ordered], ["1-0", "4-0", "2-0"])

    def test_full_distribution_sampling_uses_backend_disable_sentinels(self):
        hf = object.__new__(HFRollout)
        hf.settings = RolloutSettings(max_new_tokens=8, eos_token_ids=EOS)
        hf.tokenizer = _Tokenizer()
        hf_params = hf._generate_kwargs()
        self.assertEqual(hf_params["temperature"], 1.0)
        self.assertEqual(hf_params["top_p"], 1.0)
        self.assertEqual(hf_params["top_k"], 0)
        self.assertNotIn("stopping_criteria", hf_params)

        client = _TrackingClient()
        sglang = _rollout(client)
        self.addCleanup(sglang.close)
        sglang_params = sglang._sampling_params(max_new_tokens=8)
        self.assertEqual(sglang_params["temperature"], 1.0)
        self.assertEqual(sglang_params["top_p"], 1.0)
        self.assertEqual(sglang_params["top_k"], -1)
        # Generation runs to an end-of-turn token or the cap; no fence stop.
        self.assertNotIn("stop_regex", sglang_params)
        self.assertNotIn("stop", sglang_params)
        self.assertEqual(sglang_params["stop_token_ids"], [2])

    def test_completion_ids_require_pinned_top_level_contract(self):
        self.assertEqual(
            SGLangRollout._extract_completion_ids(
                {
                    "output_ids": [11, 12],
                    "meta_info": {"completion_tokens": 2},
                }
            ),
            [11, 12],
        )
        with self.assertRaisesRegex(ValueError, "top-level.*output_ids"):
            SGLangRollout._extract_completion_ids(
                {"meta_info": {"output_token_ids": [11]}}
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            SGLangRollout._extract_completion_ids(
                {
                    "output_ids": [6, 11],
                    "meta_info": {"completion_tokens": 1},
                }
            )

    def test_parallel_samples_warm_prefix_unless_radix_cache_is_disabled(self):
        class GenerateClient(_TrackingClient):
            def post(self, url: str, json: dict, timeout: float | None = None):
                if url.endswith("/generate"):
                    self.calls.append(("generate", json, timeout))
                    if json["sampling_params"]["max_new_tokens"] == 0:
                        return _Response([{"output_ids": [], "meta_info": {"completion_tokens": 0}}])
                    return _Response([
                        {"output_ids": [token_id], "meta_info": {"completion_tokens": 1}}
                        for token_id in (11, 12, 13)
                    ])
                return super().post(url, json=json, timeout=timeout)

        for disable_radix_cache in (False, True):
            with self.subTest(disable_radix_cache=disable_radix_cache):
                client = GenerateClient()
                rollout = _rollout(client, disable_radix_cache=disable_radix_cache)
                self.addCleanup(rollout.close)

                groups = rollout.generate_groups(["prompt"], num_generations=3)

                payloads = [payload for _endpoint, payload, _timeout in client.calls]
                if not disable_radix_cache:
                    prefix_payload = payloads.pop(0)
                    self.assertEqual(prefix_payload["input_ids"], [[6]])
                    self.assertEqual(prefix_payload["sampling_params"]["max_new_tokens"], 0)
                self.assertEqual(len(payloads), 1)
                self.assertEqual(payloads[0]["input_ids"], [[6], [6], [6]])
                self.assertEqual(payloads[0]["sampling_params"]["max_new_tokens"], 8)
                self.assertNotIn("n", payloads[0]["sampling_params"])
                self.assertEqual(
                    [sample.completion_ids for sample in groups[0]],
                    [[11], [12], [13]],
                )

    def test_sync_keeps_only_current_and_previous_adapter_during_rotation(self):
        client = _TrackingClient()
        rollout = _rollout(client)
        self.addCleanup(rollout.close)

        for _ in range(12):
            rollout.sync_lora(Path("adapter"))

        self.assertEqual(client.loaded, {"rl_lora_v000011"})
        self.assertEqual(client.max_loaded, 2)
        self.assertEqual(rollout.lora_name, "rl_lora_v000011")
        self.assertEqual(rollout.adapter_version, 12)
        self.assertEqual(
            [endpoint for endpoint, _payload, _timeout in client.calls[:3]],
            ["load_lora_adapter", "load_lora_adapter", "unload_lora_adapter"],
        )
        self.assertTrue(
            all(
                timeout == SGLANG_CONTROL_TIMEOUT_SECONDS
                for _endpoint, _payload, timeout in client.calls
            )
        )

    def test_failed_load_does_not_replace_active_adapter(self):
        class RejectingClient(_TrackingClient):
            def post(self, url: str, json: dict, timeout: float | None = None):
                self.calls.append((url.rsplit("/", 1)[-1], json, timeout))
                return _Response({"success": False, "message": "rejected"})

        client = RejectingClient()
        rollout = _rollout(client)
        self.addCleanup(rollout.close)

        with self.assertRaisesRegex(RuntimeError, "reported failure"):
            rollout.sync_lora(Path("adapter"))

        self.assertEqual(rollout.lora_name, "rl_lora")
        self.assertEqual(rollout.adapter_version, 0)

    def test_failed_unload_leaves_new_adapter_active(self):
        class RejectingUnloadClient(_TrackingClient):
            def post(self, url: str, json: dict, timeout: float | None = None):
                if url.endswith("/unload_lora_adapter"):
                    self.calls.append(("unload_lora_adapter", json, timeout))
                    return _Response({"success": False, "message": "busy"})
                return super().post(url, json=json, timeout=timeout)

        client = RejectingUnloadClient()
        rollout = _rollout(client)
        self.addCleanup(rollout.close)
        rollout.sync_lora(Path("adapter"))

        with self.assertRaisesRegex(RuntimeError, "reported failure"):
            rollout.sync_lora(Path("adapter"))

        self.assertEqual(rollout.lora_name, "rl_lora_v000001")
        self.assertEqual(rollout.adapter_version, 2)


if __name__ == "__main__":
    unittest.main()
