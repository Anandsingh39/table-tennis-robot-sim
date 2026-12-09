"""Optional neural tests: skipped explicitly when PyTorch is not installed."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is unavailable; neural training is not validated")
class AdaptiveLearningTests(unittest.TestCase):
    """PyTorch parts of the motion-aware self-play (skipped without torch)."""
    def test_actor_accepts_motion_features_and_initializes_cooperative_mean(self):
        from tt.ppo_policy import ActorCritic, load_policy, save_policy
        lo, hi = np.array([-0.8, 0.8, 0.35, -0.5]), np.array([0.8, 1.2, 1.0, 0.5])
        target = np.array([0.0, 0.918, 0.42, 0.0])
        actor = ActorCritic(np.zeros(25), np.ones(25), lo, hi, hidden=16)
        actor.initialize_mean(target, 20.0)
        action = actor.to_action(actor.act(torch.zeros(2, 25), deterministic=True))
        self.assertTrue(np.allclose(action.numpy(), np.tile(target, (2, 1)), atol=1e-6))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.pt"
            save_policy(actor, path)
            strategy = load_policy(path)
            self.assertTrue(np.allclose(strategy(np.zeros(25)), target, atol=1e-6))
            with self.assertRaises(ValueError):
                strategy(np.zeros(7))

    def test_game_model_uses_saved_observation_width(self):
        from tt.game_model import GameModel, load_model, save_model
        model = GameModel(3, 16, 2, np.zeros(4), np.ones(4), np.zeros(25), np.ones(25), 0.5)
        obs, action, recovery = torch.zeros(4, 25), torch.zeros(4, 4), torch.zeros(4)
        outcome, nxt = model.sample(obs, action, recovery)
        self.assertEqual(tuple(nxt.shape), (4, 25))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            save_model(model, path)
            self.assertEqual(load_model(path).n_obs, 25)

    def test_uncertainty_penalty_changes_learning_targets_not_match_result(self):
        from tt.config import REPO, load_config
        from tt.ppo_policy import ActorCritic
        from tt.selfplay_ppo import League, play

        class AlwaysContinue:
            """Fake game model in which every stroke continues, with a fixed ensemble disagreement of 0.2."""
            obs_lo, obs_hi = torch.full((25,), -10.0), torch.full((25,), 10.0)

            def sample(self, obs, act, r):
                """Outcome 'continue' for every row; the next observation equals the current one."""
                return torch.zeros(len(obs), dtype=torch.long), obs.clone()

            def outcome_probs(self, obs, act, r):
                """Mean outcome probabilities (always continue) and a constant member spread of 0.2."""
                return torch.tensor([[1.0, 0.0, 0.0]]).expand(len(obs), -1), torch.full((len(obs), 3), 0.2)

        cfg = load_config(REPO / "config" / "selfplay_adaptive.yaml")
        cfg["ppo"]["max_hits"] = 4
        actor = ActorCritic(np.zeros(25), np.ones(25), [-0.8, 0.8, 0.35, -0.5], [0.8, 1.2, 1.0, 0.5], hidden=16)
        for p in actor.v.parameters():
            p.data.zero_()
        league = League(actor, cfg, np.zeros(24), 0.0, "cpu")
        rollout = play(AlwaysContinue(), league, "self", np.array(["cooperative"] * 16),
                       torch.zeros(4, 25), torch.zeros(4), cfg, np.random.default_rng(0))
        self.assertTrue(bool((rollout.result == 0).all()))
        self.assertTrue(bool((rollout.ret < 0).all()))


if __name__ == "__main__":
    unittest.main()
