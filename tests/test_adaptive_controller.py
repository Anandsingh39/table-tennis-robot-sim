"""Planning state-machine regressions with injected services; no fake physics performance claims."""

from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import numpy as np

from tt.config import REPO, load_config
from tt.feasibility import ImpactScreen
from tt.rally_player import RallyPlayer
from tt.trajectory import JointTrajectory, Quintic


class Plan:
    """Fake MPC plan: a constant trajectory with the given impact time; usable if converged or best effort."""
    def __init__(self, t, q, qd, hit, success, best=False):
        self.t_hit, self.t_end = hit, hit + 0.35
        self.q = np.vstack([q, q])
        self.q0, self.qd0 = np.array(q), np.array(qd)
        self.success, self.best_effort = success, best
        self.status, self.impact_err, self.solve_time = "ok" if success else "failed", (0.0, 0.0, 0.0), 0.001

    @property
    def usable(self):
        """As SwingPlan.usable: converged, or a best-effort fallback."""
        return self.success or self.best_effort

    def __call__(self, t):
        return self.q0.copy(), self.qd0.copy(), np.zeros_like(self.q0)


class MPC:
    """Fake MPC: records every solve and converges only when `accepts(centre, speed)` is true."""
    def __init__(self, accepts=None, best=True):
        self.accepts = accepts or (lambda centre, speed: True)
        self.best = best
        self.last, self.calls = None, []
        self.full_velocity = False
        self.screen = NS(evaluate=lambda *a: dict(score=abs(a[3][0] - 0.44), screened=True))

    def solve(self, t, q, qd, hit, centre, normal, speed, velocity, **kwargs):
        """Record the call and return a Plan (success decided by `accepts`; best effort only when allowed)."""
        self.calls.append(dict(t=t, q=q.copy(), qd=qd.copy(), centre=centre.copy(), speed=speed, **kwargs))
        ok = self.accepts(centre, speed)
        plan = Plan(t, q, qd, hit, ok, self.best and kwargs.get("allow_best_effort", True) and not ok)
        if plan.usable:
            self.last = plan
        return plan


class Predictor:
    """Fake predictor: every query crosses the requested plane 0.3 s from now with a fixed ball state."""
    def __init__(self):
        self.planes = []

    def plane_crossing(self, pos, vel, spin, axis, value, direction, table, **kwargs):
        """Record the queried plane and return the fixed crossing prediction."""
        self.planes.append((value, direction, kwargs))
        return NS(t_rel=0.3, pos=np.array([value, 0.0, 1.0]), vel=np.array([-1.0, 0.0, -1.0]), spin=np.zeros(3))


class Shots:
    """Fake shot law: a vertical paddle normal whose speed grows with |y_c|, honouring z_c and dists."""
    max_tilt = 20.0
    z_target = 0.918

    def new_stroke(self):
        """No state to reset in the fake."""
        pass

    def plan(self, pos, vel, y_c=0.0, z_c=None, dists=None, **kwargs):
        """Return a fixed shot plan for the requested aim (y_c, z_c, bounce distance)."""
        self.z_target = 0.918 if z_c is None else z_c
        return NS(n=np.array([0.0, 0.0, 1.0]), speed=1.0 + abs(y_c), v_paddle=np.array([0.0, 0.0, 1.0]),
                  v_out=np.array([1.0, 0.0, 1.0]), bounce_dist=0.42 if dists is None else dists[0],
                  tilt_deg=0.0, spin_cmd=0.0, spin=np.zeros(3))


def player(adaptive=True, sign=1.0, mpc=None):
    """A RallyPlayer on rally_adaptive.yaml with the fake predictor, shot law and MPC injected."""
    cfg = load_config(REPO / "config" / "rally_adaptive.yaml")
    cfg["rally"]["adaptation"]["enabled"] = adaptive
    cfg["coop"]["target_y_range"] = [0.0, 0.0]
    ids = NS(q_lo=np.full(8, -2.0), q_hi=np.full(8, 2.0))
    return RallyPlayer("A", sign, None, ids, np.zeros(8), cfg, None, Predictor(), None,
                       0.4, Shots(), 0.02, np.random.default_rng(0), mpc=mpc or MPC())


def tick(p, t=0.0, turn=True):
    """One planning tick of player p with a fixed incoming ball (its turn, after the bounce)."""
    p.tick(t, np.array([1.0, 0.0, 1.0]), np.array([-1.0, 0.0, -1.0]), np.zeros(3), turn, True)


class ControllerTests(unittest.TestCase):
    """Adaptive controller: extra solves only after a failure, plan adoption, recovery handling."""
    def test_successful_normal_contact_does_not_launch_extra_solves(self):
        p = player()
        tick(p)
        self.assertEqual(p.state, "SWING")
        self.assertEqual(len(p.mpc.calls), 1)
        self.assertEqual(p.controller_stats["extra_solves"], 0)

    def test_failed_normal_contact_can_choose_reachable_alternative(self):
        p = player(mpc=MPC(lambda c, s: c[0] > 0.42))
        tick(p)
        self.assertTrue(p.plan.success)
        self.assertAlmostEqual(p.active_plane, 0.44)
        self.assertEqual(p.controller_stats["contact_changes"], 1)
        self.assertLessEqual(p.controller_stats["extra_solves"], 2)
        self.assertEqual(sum(x[2] for x in p.solve_log), 1)
        self.assertFalse(p.solve_log[0][2])

    def test_alternative_offsets_mirror_for_far_robot(self):
        p = player(sign=-1.0, mpc=MPC(lambda c, s: c[0] < 0.38))
        tick(p)
        self.assertAlmostEqual(p.active_plane, 0.36)
        self.assertTrue(all(direction == 1 for _, direction, _ in p.predictor.planes))

    def test_failed_probes_keep_original_best_effort_and_warm_start(self):
        p = player(mpc=MPC(lambda c, s: False))
        tick(p)
        self.assertTrue(p.plan.best_effort)
        self.assertAlmostEqual(p.active_plane, 0.4)
        self.assertIs(p.mpc.last, p.plan)
        self.assertEqual(sum(x[2] for x in p.solve_log), 1)

    def test_failed_recovery_attempts_respect_mpc_period(self):
        p = player(mpc=MPC(lambda c, s: False, best=False))
        p.state = "RETURN"
        tick(p, 0.1)
        count = len(p.mpc.calls)
        tick(p, 0.105)
        self.assertEqual(len(p.mpc.calls), count)
        tick(p, 0.13)
        self.assertGreater(len(p.mpc.calls), count)

    def test_existing_converged_plan_is_not_replaced_by_best_effort(self):
        p = player()
        tick(p)
        plan = p.plan
        p.mpc.accepts = lambda c, s: False
        tick(p, 0.04)
        self.assertIs(p.plan, plan)
        self.assertIs(p.mpc.last, plan)
        self.assertEqual(p.controller_stats["extra_solves"], 0)

    def test_recovery_interrupt_is_continuous_and_only_on_own_turn(self):
        p = player()
        p.state = "RETURN"
        p.traj = JointTrajectory([Quintic.fit(0.0, 1.0, np.full(8, 0.2), np.zeros(8), np.zeros(8),
                                             np.zeros(8), np.zeros(8), np.zeros(8))])
        before = p.traj(0.1)
        tick(p, 0.1, turn=False)
        self.assertEqual(len(p.mpc.calls), 0)
        tick(p, 0.1)
        self.assertEqual(p.state, "SWING")
        self.assertTrue(np.allclose(p.mpc.calls[0]["q"], before[0]))
        self.assertTrue(np.allclose(p.mpc.calls[0]["qd"], before[1]))
        self.assertEqual(p.controller_stats["recovery_interrupts"], 1)

    def test_legacy_recovery_remains_noninterruptible(self):
        p = player(adaptive=False)
        p.state = "RETURN"
        tick(p, 0.1)
        self.assertEqual(p.state, "RETURN")
        self.assertEqual(len(p.mpc.calls), 0)

    def test_failed_planning_does_not_interrupt_recovery(self):
        p = player(mpc=MPC(lambda c, s: False, best=False))
        p.state = "RETURN"
        old = p.traj
        tick(p, 0.1)
        self.assertEqual(p.state, "RETURN")
        self.assertIs(p.traj, old)
        self.assertEqual(p.controller_stats["recovery_interrupts"], 0)

    def test_strategy_fallback_keeps_proposed_and_executed_actions(self):
        p = player(mpc=MPC(lambda c, speed: speed < 1.5))
        p.strategy = lambda obs: np.array([0.7, 1.1, 0.8, 0.3])
        tick(p)
        d = p.decisions[0]
        self.assertTrue(p.plan.success)
        self.assertTrue(d["fallback"])
        self.assertTrue(np.allclose(d["act"], [0.7, 1.1, 0.8, 0.3]))
        self.assertAlmostEqual(d["executed_act"][0], 0.0)
        self.assertTrue(np.allclose(p.mpc.calls[-1]["q_recovery"][0], 0.3))

    def test_strategy_decides_once_when_replanning(self):
        p = player()
        calls = []
        p.strategy = lambda obs: calls.append(obs) or np.array([0.0, 0.918, 0.42, 0.2])
        tick(p)
        tick(p, 0.04)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(p.decisions), 1)


class ScreeningTests(unittest.TestCase):
    """Contact-point screening (tt.feasibility): ranking and rejection rules."""
    def test_local_screen_ranks_reachable_pose_and_rejects_short_lead_time(self):
        fk = NS(pos=lambda q: q, rot=lambda q: np.eye(3),
                jac_pos=lambda q: np.eye(3), jac_normal=lambda q: np.zeros((3, 3)))
        cfg = load_config(REPO / "config" / "rally_adaptive.yaml")
        screen = ImpactScreen(fk, -np.ones(3), np.ones(3), np.ones(3), np.ones(3),
                              cfg["rally"]["adaptation"]["screen"])
        close = screen.evaluate(np.zeros(3), np.zeros(3), 0.5, [0.1, 0, 0], [0, 0, 1], 0.2)
        far = screen.evaluate(np.zeros(3), np.zeros(3), 0.5, [4, 0, 0], [0, 0, 1], 0.2)
        self.assertLess(close["score"], far["score"])
        short = screen.evaluate(np.zeros(3), np.zeros(3), 0.01, [0, 0, 0], [0, 0, 1], 0)
        self.assertFalse(short["screened"])
        self.assertTrue(np.isinf(short["score"]))


if __name__ == "__main__":
    unittest.main()
