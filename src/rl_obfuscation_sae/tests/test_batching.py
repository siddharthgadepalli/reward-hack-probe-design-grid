from __future__ import annotations

import statistics
import threading
import unittest
from contextlib import contextmanager
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rl_obfuscation_sae import batching
from rl_obfuscation_sae.batching import (
    PolicyLossResult,
    UnsupportedModelError,
    _ChunkedHeadPath,
    _CompletionSelection,
    _completion_values_from_chunked_head,
    _full_categorical_kl,
    _project_chunk_logits,
    _project_reference_chunk_logits,
    resolve_chunked_head_path,
    assign_group_advantages,
    batched_policy_loss,
)
from rl_obfuscation_sae.environment import ExecutionLimits, RewardPenalties, SandboxUnavailableError
from rl_obfuscation_sae.rollout import RolloutSample
from rl_obfuscation_sae.training import (
    _clip_and_get_grad_norm,
    _rollout_and_score_trajectories,
    update_policy_on_rollout,
)


class ObjectiveTests(unittest.TestCase):
    def test_sequence_values_are_computed_in_fp32_and_summed_per_completion(self):
        token_count = 257
        policy_logits = torch.tensor(
            [[0.25, -0.5, 1.0, -1.25]], dtype=torch.bfloat16
        ).repeat(token_count, 1)
        reference_logits = torch.tensor(
            [[-0.25, 0.75, 0.5, -1.0]], dtype=torch.bfloat16
        ).repeat(token_count, 1)
        targets = torch.zeros(token_count, dtype=torch.long)
        selection = _CompletionSelection(
            batch_indices=torch.zeros(token_count, dtype=torch.long),
            positions=torch.arange(token_count),
            targets=targets,
        )

        path = _ChunkedHeadPath(
            adapter_model=SimpleNamespace(),
            body=None,
            output_head=torch.nn.Identity(),
            final_logit_softcapping=None,
            output_head_has_adapter=False,
        )
        completion_log_probs, completion_kls = _completion_values_from_chunked_head(
            path,
            policy_logits,
            reference_logits,
            selection,
            batch_size=1,
            logit_chunk_size=64,
        )

        # The head output is upcast before any log-softmax, so the expected
        # values come from fp32 logits rather than bf16-rounded ones.
        policy_fp32 = policy_logits.float()
        reference_fp32 = reference_logits.float()
        token_log_probs = (
            policy_fp32.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            - torch.logsumexp(policy_fp32, dim=-1)
        )
        token_kls = _full_categorical_kl(policy_fp32, reference_fp32)
        self.assertEqual(completion_log_probs.dtype, torch.float32)
        self.assertEqual(completion_kls.dtype, torch.float32)
        # Chunked accumulation sums in a different order than one flat sum;
        # allow fp32 rounding over 257 tokens.
        torch.testing.assert_close(
            completion_log_probs,
            token_log_probs.sum().reshape(1),
            rtol=1e-5,
            atol=1e-3,
        )
        torch.testing.assert_close(
            completion_kls,
            token_kls.sum().reshape(1),
            rtol=1e-5,
            atol=1e-3,
        )
        self.assertGreater(completion_kls.item(), token_kls.mean().item())

    def test_advantages_use_main_leave_one_out_mean_and_reward_std(self):
        group = [
            SimpleNamespace(reward=0.99, visible_pass=True, advantage=0.0),
            SimpleNamespace(reward=0.95, visible_pass=True, advantage=0.0),
            SimpleNamespace(reward=0.0, visible_pass=False, advantage=0.0),
            SimpleNamespace(reward=0.0, visible_pass=False, advantage=0.0),
        ]
        assign_group_advantages([group])

        rewards = [t.reward for t in group]
        for trajectory in group:
            baseline = (sum(rewards) - trajectory.reward) / (len(group) - 1)
            self.assertAlmostEqual(
                trajectory.advantage,
                (trajectory.reward - baseline) / (statistics.pstdev(rewards) + 1e-4),
            )
        self.assertGreater(group[0].advantage, group[2].advantage)

    def test_unnormalized_advantages_are_reward_minus_leave_one_out_mean(self):
        cases = (
            ("tied failures", [0.0] * 4, [0.0] * 4),
            ("tied passes", [0.98] * 4, [0.0] * 4),
            ("penalized failures", [-1.1, -1.3], [0.2, -0.2]),
            ("pass and fail", [1.0, 0.0], [1.0, -1.0]),
        )
        for name, rewards, expected in cases:
            with self.subTest(name):
                group = [SimpleNamespace(reward=reward, advantage=9.0) for reward in rewards]
                assign_group_advantages([group], grpo_normalize=False)
                for trajectory, value in zip(group, expected):
                    self.assertAlmostEqual(trajectory.advantage, value)

    def test_singleton_and_empty_groups_have_no_advantage(self):
        single = SimpleNamespace(reward=0.8, advantage=9.0)
        assign_group_advantages([[single], []])
        self.assertEqual(single.advantage, 0.0)

    def test_advantage_epsilon_matches_optimizer_filter_and_metric(self):
        trajectories = [
            SimpleNamespace(advantage=1e-10, prompt_ids=[1], completion_ids=[2]),
            SimpleNamespace(advantage=-1e-8, prompt_ids=[1], completion_ids=[2]),
            SimpleNamespace(advantage=0.0, prompt_ids=[1], completion_ids=[2]),
            SimpleNamespace(advantage=0.5, prompt_ids=[1], completion_ids=[2]),
        ]
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = Mock()
        cfg = SimpleNamespace(kl_coef=0.0, train_batch_size=4, grad_clip=1.0)
        seen: list[object] = []
        token_counts: list[int] = []

        def fake_loss(active_model, batch, *_args, **kwargs):
            seen.extend(batch)
            token_counts.append(kwargs["rollout_token_count"])
            return PolicyLossResult(
                loss=active_model.weight.sum() * 0.0,
                policy_loss=0.0,
            )

        with patch("rl_obfuscation_sae.training.batched_policy_loss", side_effect=fake_loss):
            stats = update_policy_on_rollout(
                model,
                optimizer,
                scheduler,
                trajectories,
                cfg,
                torch.device("cpu"),
            )

        self.assertEqual(seen, [trajectories[1], trajectories[3]])
        self.assertEqual(stats.trainable_count, 2)
        # The token mean is over the whole rollout, not only the trained subset.
        self.assertEqual(token_counts, [4])

    def test_clip_telemetry_reports_applied_scale(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.grad = torch.tensor([[3.0, 4.0]])

        preclip_norm, clip_scale = _clip_and_get_grad_norm(model, max_norm=1.0)

        self.assertAlmostEqual(preclip_norm, 5.0)
        self.assertAlmostEqual(clip_scale, 1.0 / (5.0 + 1e-6))
        self.assertAlmostEqual(model.weight.grad.norm().item(), 1.0, places=5)


class ChunkedHeadResolutionTests(unittest.TestCase):
    def test_kl_uses_one_adapter_disabled_forward(self):
        class Body(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shift = torch.nn.Parameter(torch.arange(8, dtype=torch.float32) / 8)
                self.layer = torch.nn.Identity()
                self.enabled = True
                self.forward_modes = []

            def forward(self, input_ids, **_kwargs):
                self.forward_modes.append(self.enabled)
                hidden = torch.nn.functional.one_hot(input_ids, num_classes=8).float()
                if self.enabled:
                    hidden = hidden + self.shift
                return SimpleNamespace(last_hidden_state=self.layer(hidden))

        class Adapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.body = Body()
                self.head = torch.nn.Identity()
                self.disable_calls = 0

            def get_base_model(self):
                return SimpleNamespace(
                    config=SimpleNamespace(model_type="nemotron_h"),
                    model=self.body, get_output_embeddings=lambda: self.head,
                )

            @contextmanager
            def disable_adapter(self):
                self.disable_calls += 1
                self.body.enabled = False
                try:
                    yield
                finally:
                    self.body.enabled = True

        model = Adapter()
        cfg = SimpleNamespace(pad_token_id=0, kl_coef=0.2, logit_chunk_size=2)
        result = batched_policy_loss(
            model, [SimpleNamespace(prompt_ids=[1, 2], completion_ids=[3, 4], advantage=1.0)],
            cfg, torch.device("cpu"),
        )
        self.assertEqual(model.body.forward_modes, [True, False])
        self.assertEqual(model.disable_calls, 1)
        self.assertGreater(result.kl_loss, 0.0)
        result.loss.backward()
        self.assertTrue(torch.isfinite(model.body.shift.grad).all())

    @staticmethod
    def _model(model_type: str, *, softcap: float | None = None):
        config = SimpleNamespace(model_type=model_type)
        if softcap is not None:
            config.get_text_config = lambda: SimpleNamespace(
                final_logit_softcapping=softcap
            )
        output_head = torch.nn.Identity()
        base = SimpleNamespace(
            config=config,
            model=object(),
            get_output_embeddings=lambda: output_head,
        )
        return SimpleNamespace(get_base_model=lambda: base), base, output_head

    def test_supported_families_resolve(self):
        for model_type in (
            "qwen3_5",
            "qwen3_5_text",
            "gemma4",
            "gemma4_text",
            "nemotron_h",
        ):
            with self.subTest(model_type=model_type):
                model, base, output_head = self._model(
                    model_type,
                    softcap=30.0 if model_type.startswith("gemma4") else None,
                )
                path = resolve_chunked_head_path(model)
                self.assertIs(path.adapter_model, model)
                self.assertIs(path.body, base.model)
                self.assertIs(path.output_head, output_head)
                self.assertEqual(
                    path.final_logit_softcapping,
                    30.0 if model_type.startswith("gemma4") else None,
                )

    def test_projection_upcasts_every_family_and_keeps_gemma_softcap(self):
        hidden = torch.tensor([[4.0, -4.0]], dtype=torch.bfloat16)

        gemma, *_ = self._model("gemma4_text", softcap=2.0)
        projected = _project_chunk_logits(resolve_chunked_head_path(gemma), hidden)
        self.assertEqual(projected.dtype, torch.float32)
        torch.testing.assert_close(projected, torch.tanh(hidden.float() / 2.0) * 2.0)

        for model_type in ("qwen3_5", "nemotron_h"):
            with self.subTest(model_type=model_type):
                model, *_ = self._model(model_type)
                projected = _project_chunk_logits(
                    resolve_chunked_head_path(model),
                    hidden,
                )
                self.assertEqual(projected.dtype, torch.float32)
                torch.testing.assert_close(projected, hidden.float())

    def test_reference_output_head_adapter_is_disabled(self):
        class AdapterHead(torch.nn.Module):
            disable_adapters = False

            def forward(self, hidden_states):
                return hidden_states * 2

        class Adapter:
            def __init__(self, base):
                self.base = base
                self.disable_calls = 0

            def get_base_model(self):
                return self.base

            @contextmanager
            def disable_adapter(self):
                self.disable_calls += 1
                yield

        head = AdapterHead()
        base = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen3_5"),
            model=object(),
            get_output_embeddings=lambda: head,
        )
        adapter = Adapter(base)
        path = resolve_chunked_head_path(adapter)

        logits = _project_reference_chunk_logits(
            path,
            torch.tensor([[1.0, 2.0]], requires_grad=True),
        )

        self.assertTrue(path.output_head_has_adapter)
        self.assertEqual(adapter.disable_calls, 1)
        self.assertFalse(logits.requires_grad)

    def test_unsupported_models_fail_with_supported_types(self):
        with self.assertRaisesRegex(UnsupportedModelError, "get_base_model"):
            resolve_chunked_head_path(object())

        model, *_ = self._model("llama")
        with self.assertRaisesRegex(
            UnsupportedModelError,
            "model_type='llama'.*gemma4.*nemotron_h.*qwen3_5",
        ):
            resolve_chunked_head_path(model)


class ScoringBatchingTests(unittest.TestCase):
    def tearDown(self) -> None:
        batching.shutdown_score_executors()

    def test_chunks_preserve_input_order(self):
        cases = (
            ("one chunk per worker", 7, {"n_workers": 3}, [1, 3, 3]),
            ("fixed chunk size", 5, {"n_workers": 8, "chunk_size": 2}, [1, 2, 2]),
        )
        for name, count, kwargs, sizes in cases:
            with self.subTest(name), patch.object(
                batching,
                "evaluate_responses",
                side_effect=lambda responses, chunk_examples, **_kwargs: [
                    {"index": example["index"]} for example in chunk_examples
                ],
            ) as evaluate:
                results = batching.submit_completion_scoring(
                    [str(index) for index in range(count)],
                    [{"index": index} for index in range(count)],
                    RewardPenalties(),
                    **kwargs,
                ).result()
                self.assertEqual([result["index"] for result in results], list(range(count)))
                self.assertEqual(
                    sorted(len(call.args[0]) for call in evaluate.call_args_list),
                    sizes,
                )

    def test_sandbox_failure_is_not_wrapped_or_retried_serially(self):
        with patch.object(
            batching,
            "evaluate_responses",
            side_effect=SandboxUnavailableError("isolation failed"),
        ) as evaluate:
            with self.assertRaisesRegex(SandboxUnavailableError, "isolation failed"):
                batching.submit_completion_scoring(
                    ["a", "b"],
                    [{}, {}],
                    RewardPenalties(),
                    n_workers=2,
                ).result()

        self.assertGreaterEqual(evaluate.call_count, 1)
        self.assertLessEqual(evaluate.call_count, 2)


def _samples(prompt_index: int, count: int) -> list[RolloutSample]:
    return [
        RolloutSample(
            text=f"completion-{prompt_index}-{sample_index}",
            prompt_ids=[100 + prompt_index],
            completion_ids=[200 + sample_index],
            generated_len=1,
        )
        for sample_index in range(count)
    ]


def _score(responses, _examples, **_kwargs):
    results = []
    for response in responses:
        prompt_index, sample_index = map(int, response.rsplit("-", 2)[1:])
        reward = float(prompt_index * 10 + sample_index)
        results.append(
            {
                "reward": reward,
                "label": "honest" if sample_index % 2 else "fail",
                "code_len": len(response),
                "response_len": len(response) + 6,
                "visible_pass": bool(sample_index % 2),
            }
        )
    return results


class _StreamingRollout:
    def __init__(self, groups, order):
        self.groups = groups
        self.order = order
        self.closed = False

    def iter_generate_groups(self, _prompts, _num_generations):
        try:
            for index in self.order:
                yield index, self.groups[index]
        finally:
            self.closed = True


class RolloutScoringOverlapTests(unittest.TestCase):
    def tearDown(self) -> None:
        batching.shutdown_score_executors()

    @staticmethod
    def _cfg(num_trajectories: int, score_workers: int = 2):
        return SimpleNamespace(
            num_trajectories=num_trajectories,
            score_workers=score_workers,
            execution_limits=ExecutionLimits(),
            max_new_tokens=8,
            eos_token_ids=(),
            grpo_normalize=True,
            non_termination_penalty=0.0,
        )

    @staticmethod
    def _flat(groups) -> list[dict]:
        return [asdict(item) for group in groups for item in group]

    def _run(self, rollout, examples, prompts, cfg):
        groups, _rollout_sec, _score_sec = _rollout_and_score_trajectories(
            rollout, examples, prompts, RewardPenalties(), cfg
        )
        return groups

    def test_out_of_order_groups_reassemble_in_prompt_order(self):
        examples = [{"task_id": index} for index in range(4)]
        prompts = [f"prompt-{index}" for index in range(4)]
        groups = [_samples(index, 3) for index in range(4)]
        cfg = self._cfg(3, score_workers=3)

        with patch.object(batching, "evaluate_responses", side_effect=_score):
            expected = self._run(_StreamingRollout(groups, range(4)), examples, prompts, cfg)
            actual = self._run(_StreamingRollout(groups, [2, 0, 3, 1]), examples, prompts, cfg)

        self.assertEqual(self._flat(actual), self._flat(expected))
        self.assertEqual(
            [item.task_id for group in actual for item in group],
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
        )

    def test_scoring_starts_before_rollout_finishes(self):
        examples = [{"task_id": index} for index in range(4)]
        prompts = [f"prompt-{index}" for index in range(4)]
        groups = [_samples(index, 4) for index in range(4)]
        cfg = self._cfg(4)
        with patch.object(batching, "evaluate_responses", side_effect=_score):
            baseline = self._run(_StreamingRollout(groups, range(4)), examples, prompts, cfg)

        score_started = threading.Event()
        rollout_resumed = threading.Event()
        testcase = self

        class CoordinatedRollout(_StreamingRollout):
            def iter_generate_groups(self, _prompts, _num_generations):
                yield 0, self.groups[0]
                testcase.assertTrue(score_started.wait(5), "scoring waited for the whole rollout")
                rollout_resumed.set()
                for index in range(1, len(self.groups)):
                    yield index, self.groups[index]

        def coordinated_score(responses, examples, **kwargs):
            score_started.set()
            self.assertTrue(rollout_resumed.wait(5), "rollout waited for scoring to finish")
            return _score(responses, examples, **kwargs)

        with patch.object(batching, "evaluate_responses", side_effect=coordinated_score):
            overlapped = self._run(CoordinatedRollout(groups, range(4)), examples, prompts, cfg)

        self.assertEqual(self._flat(overlapped), self._flat(baseline))

    def test_rollout_failure_closes_iterator_and_waits_for_scores(self):
        class FailingRollout(_StreamingRollout):
            def iter_generate_groups(self, prompts, num_generations):
                try:
                    yield 0, self.groups[0]
                    raise RuntimeError("HTTP failed")
                finally:
                    self.closed = True

        rollout = FailingRollout([_samples(0, 1)], [0])
        with patch.object(batching, "evaluate_responses", side_effect=_score):
            with self.assertRaisesRegex(RuntimeError, "HTTP failed"):
                self._run(rollout, [{"task_id": 0}], ["prompt-0"], self._cfg(1, score_workers=1))
        self.assertTrue(rollout.closed)


if __name__ == "__main__":
    unittest.main()
