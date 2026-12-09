"""Cheap paddle-state screening before additional MPC attempts.

Block: M7 (rally), adaptive controller — ranks alternative contact points before extra MPC solves.

This is a local IK/velocity heuristic, not a proof of dynamic feasibility.
The normal contact candidate always gets a full MPC attempt first. Additional
candidates are ranked here and still require a converged constrained MPC solve.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, lsq_linear


class ImpactScreen:
    """Cheap pre-check of alternative contact points before the expensive MPC: a bounded IK solve per candidate,
    scored by pose residual and joint travel (a ranking, not a guarantee).
    """
    def __init__(self, fk, q_lo, q_hi, qd_max, a_max, settings):
        self.fk = fk
        self.lo, self.hi = np.asarray(q_lo), np.asarray(q_hi)
        self.vmax, self.amax = np.asarray(qd_max), np.asarray(a_max)
        self.s = settings

    def evaluate(self, q0, qd0, duration, centre, normal, speed, velocity=None):
        """Score one candidate impact (paddle centre, normal, speed) reachable from (q0, qd0) in `duration` seconds;
        lower is better, inf = rejected.
        """
        s = self.s
        if not np.isfinite(duration) or duration < s["min_time"]:
            return dict(score=np.inf, screened=False, reason="insufficient time")
        q0, qd0 = np.asarray(q0), np.asarray(qd0)
        centre, normal = np.asarray(centre), np.asarray(normal)
        p_scale = s["position_scale"]
        n_scale = 2 * np.sin(np.deg2rad(s["normal_scale_deg"]) / 2)
        span = self.hi - self.lo

        def residual(q):
            """Scaled IK residual: paddle position error, normal error, posture term."""
            pos = np.asarray(self.fk.pos(q)).ravel()
            n = np.asarray(self.fk.rot(q))[:, 2]
            return np.r_[(pos - centre) / p_scale, (n - normal) / n_scale,
                         s["posture_weight"] * (q - q0) / span]

        def jacobian(q):
            """Jacobian of residual() from the symbolic paddle FK."""
            return np.vstack([np.asarray(self.fk.jac_pos(q)) / p_scale,
                              np.asarray(self.fk.jac_normal(q)) / n_scale,
                              s["posture_weight"] * np.diag(1 / span)])

        result = least_squares(residual, np.clip(q0, self.lo, self.hi), jac=jacobian,
                               bounds=(self.lo, self.hi), max_nfev=s["ik_max_evaluations"],
                               ftol=s["ik_tolerance"], xtol=s["ik_tolerance"], gtol=s["ik_tolerance"])
        q = result.x
        jp = np.asarray(self.fk.jac_pos(q))
        A = jp if velocity is not None else normal.reshape(1, 3) @ jp
        target = np.asarray(velocity) if velocity is not None else np.array([speed])
        fit = lsq_linear(A, target, bounds=(-self.vmax, self.vmax))
        pos_error = float(np.linalg.norm(np.asarray(self.fk.pos(q)).ravel() - centre))
        n_error = float(np.linalg.norm(np.asarray(self.fk.rot(q))[:, 2] - normal))
        v_error = float(np.linalg.norm(A @ fit.x - target))
        travel = float(np.max(np.abs(q - q0) / (self.vmax * duration)))
        acceleration = float(np.max(np.abs(fit.x - qd0) / (self.amax * duration)))
        score = pos_error / p_scale + n_error / n_scale + v_error / s["velocity_scale"]
        score += s["motion_weight"] * (travel + acceleration)
        return dict(score=float(score), screened=True, position_error=pos_error,
                    normal_chord_error=n_error, velocity_error=v_error,
                    travel_fraction=travel, acceleration_fraction=acceleration)
