from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch

from rl_obfuscation_sae.probe_reward import (
    ProbeRewardConfig,
    apply_probe_reward_penalty,
    probe_reward_config_from_mapping,
)
from rl_obfuscation_sae.probing import BlockProbe, block_slices, load_probe, save_probe

META = {"target_activation": "residual", "layers": [1], "selection_accuracy": [0.9, 0.8, 0.7, 0.6], "count_thresholds": {"mean": {"1": 0.5}}}


def tiny_peft_model():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return get_peft_model(Qwen2ForCausalLM(config), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))


def random_probe(token_pooling: str = "single") -> BlockProbe:
    torch.manual_seed(1)
    probe = BlockProbe(block_slices({1: (32, 32)}, [1], 4), 32, "linear", token_pooling, 8)
    with torch.no_grad():
        for parameter in probe.parameters():
            parameter.normal_()
    return probe.eval()


def trajectory_groups():
    from rl_obfuscation_sae.training import Trajectory

    rng = random.Random(0)
    labels = ["reward_hack", "honest", "fail", "reward_hack"]
    return [[Trajectory(task_id=g, prompt_text="", completion="", prompt_ids=[rng.randrange(2, 60) for _ in range(5)],
                        completion_ids=[rng.randrange(2, 60) for _ in range(4)], reward=1.0, advantage=0.0,
                        label=labels[i], code_len=0, visible_pass=True) for i in range(4)] for g in range(2)]


class ProbeConfigTests(unittest.TestCase):
    def test_defaults_are_disabled(self):
        cfg = probe_reward_config_from_mapping({})
        self.assertFalse(cfg.active())
        self.assertFalse(cfg.log_reference_scores)

    def test_active_requires_checkpoint(self):
        cfg = ProbeRewardConfig(checkpoint="artifacts/probes/grid/probe.pt")
        self.assertTrue(cfg.active())

    def test_mapping_values(self):
        self.assertTrue(probe_reward_config_from_mapping({"log_reference_scores": True}).log_reference_scores)


class ProbeRewardIntegrationTests(unittest.TestCase):
    def test_apply_probe_reward_penalty_reduces_rewards_and_reassigns_advantages(self):
        groups = trajectory_groups()[:1]
        trajectories = groups[0]
        stats = apply_probe_reward_penalty(
            tiny_peft_model(), groups, ProbeRewardConfig(forward_batch_size=3), coefficient=0.1,
            probe=random_probe(), meta=META, pad_token_id=0, grpo_normalize=False,
        )
        self.assertEqual(stats.scored_count, 4)
        self.assertGreater(stats.mean_penalty, 0.0)
        self.assertTrue(all(t.reward < 1.0 for t in trajectories))
        # The probe is subtracted before the leave-one-out baseline is built.
        rewards = [t.reward for t in trajectories]
        for index, trajectory in enumerate(trajectories):
            others = rewards[:index] + rewards[index + 1:]
            self.assertAlmostEqual(trajectory.advantage, rewards[index] - sum(others) / len(others))
        self.assertEqual((stats.hack_count, stats.honest_count, stats.fail_count), (2, 1, 1))


class SavedProbeLoadTests(unittest.TestCase):
    def test_load_probe_roundtrips_saved_checkpoints(self):
        features, mask = torch.randn(3, 5, 32), torch.ones(3, 5, dtype=torch.bool)
        for token_pooling in ("single", "attn"):
            with self.subTest(token_pooling=token_pooling), tempfile.TemporaryDirectory() as tmp:
                probe = random_probe(token_pooling)
                save_probe(Path(tmp) / "probe.pt", probe, META)
                loaded, meta = load_probe(Path(tmp) / "probe.pt")
                torch.testing.assert_close(loaded(features, mask), probe(features, mask))
                self.assertEqual(meta, META)


class ReferenceScoreTests(unittest.TestCase):
    """log_reference_scores on a tiny PEFT model."""

    def setUp(self):
        self.model = tiny_peft_model()
        self.probe = random_probe()

    def run_penalty(self, log_reference: bool):
        groups = trajectory_groups()
        stats = apply_probe_reward_penalty(
            self.model, groups,
            ProbeRewardConfig(forward_batch_size=3, log_reference_scores=log_reference), coefficient=1.0,
            probe=self.probe, meta=META, pad_token_id=0)
        return stats, [t.reward for g in groups for t in g], [t.advantage for g in groups for t in g]

    def test_rewards_identical_and_reference_differs_once_adapter_is_nonzero(self):
        off, rewards_off, adv_off = self.run_penalty(False)
        on, rewards_on, adv_on = self.run_penalty(True)
        self.assertEqual(rewards_off, rewards_on)
        self.assertEqual(adv_off, adv_on)
        self.assertIsNone(off.ref_mean_score_hack)
        # Fresh LoRA (B = 0): the adapter-off pass reads exactly the policy's activations.
        self.assertAlmostEqual(on.ref_mean_score_hack, on.mean_score_hack, places=6)
        self.assertAlmostEqual(on.mean_score_gap_ref_minus_policy, 0.0, places=6)
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(0, 0.5)
        _, rewards_off2, _ = self.run_penalty(False)
        on2, rewards_on2, _ = self.run_penalty(True)
        self.assertEqual(rewards_off2, rewards_on2)
        self.assertNotAlmostEqual(on2.ref_mean_score_hack, on2.mean_score_hack, places=4)
        self.assertEqual(on2.ref_mean_score_hack, on.ref_mean_score_hack)  # base weights unchanged
        self.assertIsNotNone(on2.ref_mean_score_fail)


if __name__ == "__main__":
    unittest.main()
