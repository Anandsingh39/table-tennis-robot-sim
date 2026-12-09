"""Motion-aware observations, action provenance, and fair comparisons without GPU/physics dependencies."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from tt.config import REPO, load_config
from tt.evaluation import paired_comparison
from tt.selfplay_data import point_transitions, read_shards, stack
from tt.selfplay_protocol import controller_signature, match_statistics, require_compatible
from tt.strategy import LinearPolicy, features, observation_size

sys.path.insert(0, str(REPO / "scripts"))
from compare_controllers import variant_config


class ObservationTests(unittest.TestCase):
    """Motion-aware (25-feature) observations: content, order and validation."""
    def setUp(self):
        """A prediction and a context with known values for the feature checks."""
        self.cfg = load_config(REPO / "config" / "selfplay_adaptive.yaml")
        self.pred = NS(t_rel=0.3, pos=np.array([0.4, 0.1, 0.95]), vel=np.array([-3.0, 0.2, -1.0]))
        self.ctx = dict(own_rail=0.1, opp_rail=-0.2, own_q_normalized=np.arange(7) / 10,
                        own_qd_normalized=-np.arange(7) / 10, own_rail_velocity=0.4,
                        opp_rail_velocity=-0.6, recovery_remaining=0.2)

    def test_new_features_include_lead_time_and_measured_motion(self):
        out = features(self.pred, 1.0, self.cfg, self.ctx)
        self.assertEqual(out.shape, (25,))
        self.assertAlmostEqual(out[7], 0.3)
        self.assertTrue(np.allclose(out[8:15], self.ctx["own_q_normalized"]))
        self.assertTrue(np.allclose(out[15:22], self.ctx["own_qd_normalized"]))
        self.assertTrue(np.allclose(out[22:], [0.2, 0.3, 0.2]))

    def test_legacy_prefix_is_identical_and_cem_can_use_it(self):
        new = features(self.pred, 1.0, self.cfg, self.ctx)
        legacy_cfg = deepcopy(self.cfg)
        legacy_cfg["strategy"]["observation_version"] = 1
        old = features(self.pred, 1.0, legacy_cfg, self.ctx)
        self.assertTrue(np.array_equal(old, new[:7]))
        policy = LinearPolicy(np.arange(24) / 100, np.zeros(3), np.ones(3))
        self.assertTrue(np.allclose(policy(old), policy(new)))

    def test_missing_motion_state_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "measured arm"):
            features(self.pred, 1.0, self.cfg, dict(own_rail=0, opp_rail=0))

    def test_transition_preserves_proposal_execution_and_variable_width(self):
        decisions = {"A": [dict(t=0.0, obs=[0.0] * 25, act=[0.7, 1.1, 0.8, 0.2],
                                executed_act=[0.0, 0.918, 0.42, 0.2], fallback=True)], "B": []}
        result = dict(fault="missed", by="A", decisions=decisions, hit_log=[], rail_ready=0.0)
        transitions = point_transitions(result)
        arr = stack(transitions)
        self.assertEqual(arr["obs"].shape, (1, 25))
        self.assertEqual(arr["next_obs"].shape, (1, 25))
        self.assertNotEqual(arr["act"][0, 0], arr["executed_act"][0, 0])
        self.assertEqual(stack([], obs_size=25)["obs"].shape, (0, 25))
        with self.assertRaises(ValueError):
            stack(transitions, obs_size=7)

    def test_controller_changes_invalidate_new_data_but_training_weights_do_not(self):
        signature = controller_signature(self.cfg)
        require_compatible(signature, self.cfg, "test")
        changed = deepcopy(self.cfg)
        changed["mpc"]["w_end"] += 1
        self.assertNotEqual(signature, controller_signature(changed))
        with self.assertRaisesRegex(ValueError, "Collect new transitions"):
            require_compatible(signature, changed, "test")
        with self.assertRaises(ValueError):
            require_compatible(None, self.cfg, "unversioned")
        changed = deepcopy(self.cfg)
        changed["ppo"]["uncertainty_penalty"] = 0.5
        self.assertEqual(signature, controller_signature(changed))

    def test_shard_reader_enforces_motion_schema_and_controller_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.npz"
            np.savez_compressed(path, obs=np.zeros((2, 25)), act=np.zeros((2, 4)), r_recv=np.zeros(2),
                                outcome=np.array([0, -1]), next_obs=np.zeros((2, 25)), seed=np.array([1, 2]),
                                fallback=np.zeros(2, dtype=bool), hits_before=np.zeros(2),
                                controller_signature=controller_signature(self.cfg))
            loaded = read_shards([path], self.cfg)
            self.assertEqual(loaded["obs"].shape, (1, 25))
            self.assertEqual(loaded["serve_seed"].tolist(), [1, 2])
            other = deepcopy(self.cfg)
            other["rally"]["adaptation"]["enabled"] = False
            with self.assertRaises(ValueError):
                read_shards([path], other)
            with self.assertRaises(ValueError):
                read_shards([], self.cfg)


class ComparisonTests(unittest.TestCase):
    """Match scoring: errors and time limits are not draws; fair paired comparisons."""
    def test_runtime_errors_and_time_limits_are_not_game_draws(self):
        records = [dict(winner="A", fault="missed", hits=3), dict(winner="A", fault="missed", hits=2),
                   dict(winner=None, fault="max hits", hits=4), dict(winner=None, fault="error: worker", hits=0),
                   dict(winner=None, fault="time limit", hits=1)]
        stats = match_statistics(records)
        self.assertEqual([stats[k] for k in ("wins", "losses", "draws", "errors", "truncated")], [1, 1, 1, 1, 1])
        self.assertAlmostEqual(stats["score"], 0.3)
        self.assertFalse(stats["eligible_for_selection"])
        self.assertEqual(match_statistics([])["score"], None)

    def test_ablation_changes_only_requested_mechanisms(self):
        cfg = load_config(REPO / "config" / "rally_adaptive.yaml")
        before = deepcopy(cfg)
        base, contact, recovery, both = [variant_config(cfg, v) for v in ("baseline", "contact", "recovery", "adaptive")]
        self.assertEqual(cfg, before)
        self.assertFalse(base["rally"]["adaptation"]["enabled"])
        self.assertTrue(contact["rally"]["adaptation"]["contact_search"])
        self.assertFalse(contact["rally"]["adaptation"]["interrupt_recovery"])
        self.assertFalse(recovery["rally"]["adaptation"]["contact_search"])
        self.assertTrue(both["rally"]["adaptation"]["recovery_in_mpc"])
        for section in ("physics", "mpc", "launcher", "robot", "coop"):
            self.assertEqual(base[section], both[section])

    def test_paired_outcomes_do_not_invent_hits_for_execution_errors(self):
        base = [dict(seed=1, hits=0), dict(seed=2, hits=4), dict(seed=3, hits=None, error="failed")]
        other = [dict(seed=1, hits=4), dict(seed=2, hits=0), dict(seed=3, hits=4)]
        report = paired_comparison(base, other, 3)
        self.assertEqual(report["complete_pairs"], 2)
        self.assertEqual(report["error_pairs"], 1)
        self.assertEqual(report["only_changed_reached"], 1)
        self.assertEqual(report["only_baseline_reached"], 1)
        self.assertEqual(report["mean_observed_hit_difference"], 0.0)


if __name__ == "__main__":
    unittest.main()
