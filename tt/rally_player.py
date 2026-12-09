"""Rally planning state machine; physics services are injected for independent testing.

Block: M5–M7 (rally) — one robot's predict / shot-choice / MPC-swing / recovery state machine.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from tt.trajectory import JointTrajectory, Quintic

if TYPE_CHECKING:
    import mujoco
    from tt.aero import AeroParams
    from tt.model import SceneIds
    from tt.mpc import SwingPlan
    from tt.predictor import BallPredictor
    from tt.shot import CoopShot


def adopt_plan(plan, current) -> bool:
    """A best-effort plan must not replace a converged plan already in execution."""
    return plan.success or (plan.best_effort and not (current is not None and current.success))


@dataclass
class Shot:
    """One planned shot of a rally player: impact time, paddle centre / normal / speed, the shot plan."""
    player: str
    t_plan: float
    t_hit: float
    c_star: np.ndarray
    n: np.ndarray
    speed: float
    v_out: np.ndarray
    bounce_dist: float
    tilt_off_deg: float
    spin_cmd: float = 0.0
    spin_out: np.ndarray | None = None
    v_paddle: np.ndarray | None = None
    contact_offset: float = 0.0


@dataclass
class RallyPlayer:
    """One robot in the two-robot rally: chooses a shot (strategy or cooperative law), plans the swing with the MPC,
    follows through and recovers along its rail.
    """
    name: str
    sign: float                   # +1 near end (hits toward +x), -1 far end
    m: mujoco.MjModel
    ids: SceneIds
    q_ready: np.ndarray
    cfg: dict
    params: AeroParams
    predictor: BallPredictor
    table: object
    x_plane: float                # own hitting plane (ball-centre x at impact)
    coop: CoopShot
    h: float
    rng: np.random.Generator
    strategy: object = None       # optional shot strategy: callable(obs) -> (y_h, z_c, d_b) in the hitter's frame (RL)
    state: str = "WAIT"
    plan: SwingPlan | None = None
    shots: list[Shot] = field(default_factory=list)
    solve_times: list[float] = field(default_factory=list)
    solve_log: list[tuple] = field(default_factory=list)     # (success, best_effort, adopted, status, impact_err) per solve

    mpc: object = field(default=None, repr=False)

    def __post_init__(self):
        if self.mpc is None:
            from tt.mpc import SwingMPC
            self.mpc = SwingMPC(self.m, self.ids, self.cfg, self.q_ready)
        q, z = self.q_ready, np.zeros_like(self.q_ready)
        self.traj = JointTrajectory([Quintic.fit(0.0, 1.0, q, z, z, q, z, z)])
        self.t_hit, self.next_solve, self.y_target, self.spin_cmd = np.inf, -np.inf, 0.0, 0.0
        self.z_target, self.d_choice = None, None
        self.ctx = {"own_rail": 0.0, "opp_rail": 0.0}
        self.decisions: list = []              # dict(t, obs, act, fallback) per stroke when a strategy is used
        self.pending = None                    # this ball's decision (or "fallback"); cleared after the stroke
        self.fallbacks = 0                     # chosen shots that could not be made (cooperative shot used)
        self.spin_downgrades = 0               # spin shots played flat because the spin was out of reach
        self.recover = None                    # strategy's rail recovery target (own joint coordinate); None = ready pose
        self.active_plane = self.x_plane
        self.adaptation = self.cfg.get("rally", {}).get("adaptation", {})
        self.adaptive = self.adaptation.get("enabled", False)
        self.controller_stats = dict(extra_solves=0, contact_changes=0, recovery_interrupts=0,
                                     strategy_adjustments=0, screened_candidates=0)
        self.contact_diagnostics = []

    def desired(self, t: float):
        """Desired joint state: the MPC plan while swinging, otherwise the recovery trajectory."""
        return self.plan(t) if self.state == "SWING" else self.traj(t)

    def recovery_pose(self) -> np.ndarray:
        """Pose to return to after a stroke: the ready pose, with the rail at the strategy's recovery target if any."""
        q = self.q_ready.copy()
        if self.recover is not None and self.cfg["robot"].get("rail", {}).get("enabled", False):
            margin = self.cfg["mpc"]["joint_margin"]
            q[0] = np.clip(self.recover, self.ids.q_lo[0] + margin, self.ids.q_hi[0] - margin)
        return q

    def _prediction(self, pos, vel, spin, bounced, plane):
        return self.predictor.plane_crossing(pos, vel, spin, 0, plane, -self.sign, self.table,
                                             require_bounce=True, already_bounced=bounced)

    def _solve(self, t, q0, qd0, pred, cp, extra=False):
        kwargs = {}
        if self.adaptive:
            kwargs["allow_best_effort"] = not extra
            if self.adaptation["recovery_in_mpc"]:
                kwargs["q_recovery"] = self.recovery_pose()
        plan = self.mpc.solve(t, q0, qd0, t + pred.t_rel, pred.pos - self.h * cp.n,
                              cp.n, cp.speed, cp.v_paddle, **kwargs)
        index = len(self.solve_log)
        self.solve_times.append(plan.solve_time)
        self.solve_log.append((plan.success, plan.best_effort, False, plan.status, plan.impact_err))
        if extra:
            self.controller_stats["extra_solves"] += 1
        return plan, index

    def _choose(self, t, pos, vel, spin, bounced, pred, cp, q0, qd0):
        """Return (plan, log index, prediction, shot, shot solver, strategy fallback).

        Probe candidates transactionally: their shot warm starts and MPC warm
        starts must not replace the selected trajectory if a probe fails.
        """
        current = self.plan if self.state == "SWING" else None
        warm = self.mpc.last
        primary = None
        if cp is not None:
            plan, index = self._solve(t, q0, qd0, pred, cp)
            primary = (plan, index, pred, cp, self.coop, False)
            if plan.success:
                return primary
        if (not self.adaptive or not self.adaptation["contact_search"] or
                (current is not None and current.success)):
            if self.adaptive:
                self.mpc.last = current if current is not None else warm
            return primary

        candidates = []
        profiles = [(self.y_target, self.z_target, self.d_choice, False)]
        if (self.strategy is not None and self.pending != "fallback" and
                self.adaptation["try_cooperative_fallback"]):
            profiles.append((0.0, None, None, True))
        offsets = [0.0, *self.adaptation["contact_offsets"]]
        for offset in offsets:
            plane = self.x_plane + self.sign * offset
            pp = pred if np.isclose(plane, self.active_plane) else self._prediction(pos, vel, spin, bounced, plane)
            if pp is None or pp.t_rel < self.adaptation["screen"]["min_time"]:
                continue
            for y, z, distance, fallback in profiles:
                if not fallback and np.isclose(plane, self.active_plane) and cp is not None:
                    continue                       # the primary candidate has already been solved
                solver = deepcopy(self.coop)
                solver.new_stroke()
                shot = solver.plan(pp.pos, pp.vel, y_c=y, w_in=pp.spin if pp.spin is not None else spin,
                                   spin_cmd=self.spin_cmd, z_c=z,
                                   dists=None if distance is None else [distance])
                if shot is None:
                    continue
                if self.spin_cmd and (shot.tilt_deg > solver.max_tilt or
                                      np.linalg.norm(shot.v_paddle) > self.cfg["coop"].get("max_paddle_speed", np.inf)):
                    continue                       # never bypass the existing reachable-spin gate
                centre = pp.pos - self.h * shot.n
                try:
                    screen = self.mpc.screen.evaluate(q0, qd0, pp.t_rel, centre, shot.n, shot.speed,
                                                       shot.v_paddle if self.mpc.full_velocity else None)
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    screen = dict(score=np.inf, screened=False, reason=str(exc))
                self.controller_stats["screened_candidates"] += 1
                self.contact_diagnostics.append(dict(t=float(t), offset=float(offset), fallback=fallback, **screen))
                candidates.append((screen["score"], pp, shot, solver, fallback))
        candidates.sort(key=lambda x: x[0])
        for _, pp, shot, solver, fallback in candidates[:self.adaptation["max_extra_solves"]]:
            self.mpc.last = warm
            plan, index = self._solve(t, q0, qd0, pp, shot, extra=True)
            if plan.success:
                return plan, index, pp, shot, solver, fallback
        self.mpc.last = primary[0] if primary is not None and primary[0].usable else warm
        return primary

    def tick(self, t, pos, vel, spin, my_turn: bool, bounced: bool) -> None:
        """Planning step: when it is this player's ball, predict the crossing, decide the shot once per ball, and
        (re)solve the MPC until the freeze time; otherwise recover.
        """
        rc, mc = self.cfg["rally"], self.cfg["mpc"]
        if self.state == "SWING" and t >= self.plan.t_end:
            self.pending = None
            q_end, z = self.plan.q[-1], np.zeros_like(self.q_ready)
            self.traj = JointTrajectory([Quintic.fit(t, rc["return_time"], q_end, z, z,
                                                    self.recovery_pose(), z, z)])
            self.state = "RETURN"
        if self.state == "RETURN" and t >= self.traj.t_end:
            self.state = "WAIT"
        can_interrupt = self.adaptive and self.adaptation["interrupt_recovery"] and my_turn
        if (self.state == "RETURN" and not can_interrupt) or (self.state == "WAIT" and not my_turn):
            return
        if self.state == "SWING" and (t >= self.t_hit - mc["freeze_time"] or t < self.next_solve):
            return
        if self.adaptive and t < self.next_solve:
            return                              # failed WAIT/RETURN attempts share the MPC period too
        if self.state != "SWING":
            self.active_plane = self.x_plane
        pred = self._prediction(pos, vel, spin, bounced, self.active_plane)
        if pred is None or (self.state != "SWING" and pred.t_rel > rc["plan_horizon"]):
            return
        replan = self.state == "SWING"
        cc = self.cfg["coop"]
        if not replan:
            self.coop.new_stroke()
            self.y_target = self.rng.uniform(*cc.get("target_y_range", [0.0, 0.0]))
            self.z_target, self.d_choice = None, None
            if self.strategy is not None:
                if self.pending is None:
                    from tt.strategy import features
                    context = dict(self.ctx)
                    context["recovery_remaining"] = max(0.0, self.traj.t_end - t) if self.state == "RETURN" else 0.0
                    obs = features(pred, self.sign, self.cfg, context)
                    act = np.asarray(self.strategy(obs), float)
                    if act.shape not in ((3,), (4,)) or not np.isfinite(act).all():
                        raise ValueError("A shot strategy must return three or four finite action values")
                    y_h, z_c, d_b = act[:3]
                    self.recover = float(act[3]) if len(act) > 3 else None
                    self.pending = (self.sign * y_h, z_c, d_b)
                    self.decisions.append(dict(t=t, obs=obs, act=act.copy(), fallback=False,
                                               executed_act=None, adjustment_reason=None))
                if self.pending != "fallback":
                    self.y_target, self.z_target, self.d_choice = self.pending
            spins = cc.get("spin_choices", [0.0])
            self.spin_cmd = float(spins[self.rng.integers(len(spins))]) if len(spins) > 1 else float(spins[0])
        w_in = pred.spin if pred.spin is not None else spin
        cp = self.coop.plan(pred.pos, pred.vel, y_c=self.y_target, replan=replan, w_in=w_in,
                            spin_cmd=self.spin_cmd, z_c=self.z_target,
                            dists=None if self.d_choice is None else [self.d_choice])
        if cp is None and not replan and self.strategy is not None and self.pending != "fallback":
            self.pending, self.fallbacks = "fallback", self.fallbacks + 1
            self.decisions[-1].update(fallback=True, adjustment_reason="ball-flight solve failed")
            self.y_target, self.z_target, self.d_choice = 0.0, None, None
            self.coop.new_stroke()
            cp = self.coop.plan(pred.pos, pred.vel, y_c=0.0, w_in=w_in, spin_cmd=self.spin_cmd)
        if (cp is not None and not replan and self.spin_cmd != 0.0 and
                (cp.tilt_deg > self.coop.max_tilt or np.linalg.norm(cp.v_paddle) > cc.get("max_paddle_speed", np.inf))):
            self.spin_cmd, self.spin_downgrades = 0.0, self.spin_downgrades + 1
            self.coop.new_stroke()
            cp = self.coop.plan(pred.pos, pred.vel, y_c=self.y_target, w_in=w_in, spin_cmd=0.0,
                                z_c=self.z_target, dists=None if self.d_choice is None else [self.d_choice])
        if cp is None and not self.adaptive:
            return
        q0, qd0, _ = self.desired(t)
        choice = self._choose(t, pos, vel, spin, bounced, pred, cp, q0, qd0)
        self.next_solve = t + mc["period"]
        if choice is None:
            return
        plan, index, pred, cp, solver, fallback = choice
        adopt = adopt_plan(plan, self.plan if self.state == "SWING" else None)
        self.solve_log[index] = (plan.success, plan.best_effort, adopt, plan.status, plan.impact_err)
        if not adopt:
            if self.adaptive and self.state == "SWING":
                self.mpc.last = self.plan
            return
        if self.state == "RETURN":
            self.controller_stats["recovery_interrupts"] += 1
        if self.adaptive and not np.isclose(pred.pos[0], self.active_plane):
            self.controller_stats["contact_changes"] += 1
        self.active_plane = float(pred.pos[0])
        self.coop, self.mpc.last = solver, plan
        if fallback:
            self.pending, self.fallbacks = "fallback", self.fallbacks + 1
            self.y_target, self.z_target, self.d_choice = 0.0, None, None
            self.decisions[-1].update(fallback=True, adjustment_reason="own MPC request infeasible")
            self.controller_stats["strategy_adjustments"] += 1
        if self.strategy is not None and self.decisions:
            recovery = self.recovery_pose()[0] if self.cfg["robot"].get("rail", {}).get("enabled", False) else 0.0
            self.decisions[-1]["executed_act"] = np.array([self.sign * self.y_target, self.coop.z_target,
                                                          cp.bounce_dist, recovery])
        self.plan, self.t_hit, self.state = plan, plan.t_hit, "SWING"
        rec = Shot(self.name, t, plan.t_hit, pred.pos - self.h * cp.n, cp.n, cp.speed, cp.v_out,
                   cp.bounce_dist, cp.tilt_deg, cp.spin_cmd, cp.spin, cp.v_paddle,
                   self.sign * (self.active_plane - self.x_plane))
        if replan and self.shots and self.shots[-1].t_hit > t - 1.0:
            self.shots[-1] = rec
        else:
            self.shots.append(rec)
