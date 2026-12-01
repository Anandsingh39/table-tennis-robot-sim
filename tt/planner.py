"""M7 — Motion planner: impact joint state (IK + velocity) and quintic joint trajectories.

Impact state. For a desired paddle centre p*, normal n* and velocity v* at time t*:
  q*  = IK(p*, n*)                         (tt.kinematics; spin about n is free, posture prior picks it)
  q̇*  = J⁺ [v*; 0; 0]                      J = 5x7 task Jacobian (centre velocity + tilt rates);
                                           the two zeros ask for no tilting at impact; J⁺ is the
                                           (damped) minimum-norm pseudo-inverse.
Trajectory. A quintic per joint matches position, velocity and acceleration at both ends:
  approach:  (q, q̇, q̈)(t_now) -> (q*, q̇*, 0) at t*      (re-planned from the current desired
                                                       state, so q_d stays C2-continuous)
  return:    (q*, q̇*, 0) at t* -> (q_ready, 0, 0) at t* + T_return   (follow-through + return)
"""

from __future__ import annotations

import mujoco
import numpy as np

from tt.kinematics import refine_paddle_pose, solve_paddle_pose_cfg, task_jacobian
from tt.model import SceneIds
from tt.trajectory import JointTrajectory, Quintic



def impact_joint_state(m: mujoco.MjModel, d_scratch: mujoco.MjData, ids: SceneIds, cfg: dict,
                       p, n, v, q_seed, warm: bool = False):
    """(q*, q̇*, info) achieving paddle centre p, normal n and centre velocity v (no tilt rate).

    warm=True: q_seed is a nearby impact pose (previous plan) -> fast damped Gauss-Newton refinement,
    falling back to the full two-stage IK if it does not converge.
    """
    pl = cfg["planner"]
    ok = False
    if warm:
        q, p_ik, n_ik, ok = refine_paddle_pose(m, d_scratch, ids, p, n, q_seed, pl["ik_refine_damping"],
                                               pl["ik_refine_tol"], pl["ik_refine_max_iter"])
    if not ok:
        q, p_ik, n_ik = solve_paddle_pose_cfg(m, ids, cfg, p, n, q0=q_seed)
    J = task_jacobian(m, d_scratch, ids, q)
    lam = cfg["planner"]["pinv_damping"]
    xdot = np.concatenate([np.asarray(v, float), np.zeros(2)])
    qd = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(J.shape[0]), xdot)
    info = dict(ik_pos_err=float(np.linalg.norm(p_ik - p)),
                ik_normal_err_deg=float(np.rad2deg(np.arccos(np.clip(n_ik @ n, -1, 1)))),
                task_vel_err=float(np.linalg.norm(J @ qd - xdot)))
    return q, qd, info


def plan_stroke(t_now, q0, qd0, qdd0, t_hit, q_hit, qd_hit, t_return, q_ready) -> JointTrajectory:
    """Two quintic segments: current state -> impact state (q*, qd*) at t_hit, then -> ready pose at rest."""
    approach = Quintic.fit(t_now, t_hit - t_now, q0, qd0, qdd0, q_hit, qd_hit, np.zeros_like(q_hit))
    ret = Quintic.fit(t_hit, t_return, q_hit, qd_hit, np.zeros_like(q_hit), q_ready, np.zeros_like(q_hit),
                      np.zeros_like(q_hit))
    return JointTrajectory([approach, ret])


def trajectory_stats(traj: JointTrajectory, ids: SceneIds, t0: float, dt: float) -> dict:
    """Joint-limit margin and peak joint speed / acceleration of a planned trajectory."""
    ts = np.arange(t0, traj.t_end + dt, dt)
    Q = np.array([traj(t) for t in ts])          # (N, 3, 7)
    q, qd, qdd = Q[:, 0], Q[:, 1], Q[:, 2]
    return dict(min_margin=float(np.min(np.minimum(q - ids.q_lo, ids.q_hi - q))),
                max_qd=np.abs(qd).max(axis=0), max_qdd=np.abs(qdd).max(axis=0))
