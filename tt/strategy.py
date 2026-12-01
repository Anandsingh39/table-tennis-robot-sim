"""Self-play shot strategy (RL add-on to the E2 rally): WHAT shot to play; the MPC still decides HOW to swing.

Decision (once per stroke, at the first plan): in the hitter's own frame (x toward the opponent, y to its left;
the far robot's frame is the near robot's rotated 180 deg, so one policy plays from either end = self-play)
    action a = (y_c, z_c, d_b):  where the ball crosses the opponent's hitting plane (lateral y_c, height z_c) and
                                 how far past the net it bounces (d_b); the cooperative law then solves the flight.
Observation o (hitter frame, normalised): incoming impact point (y, z - z_hit), incoming velocity (3),
own rail position, opponent rail position.
Policy: a = lo + (hi - lo) (tanh(W o + b) + 1) / 2  (deterministic; 3 x 8 = 24 parameters).
Training (scripts/selfplay_es.py): cross-entropy method in parameter space with self-play (candidates play
points against the current mean policy), i.e. evolution strategies as used for table tennis by Gao et al. [11].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_OBS = 7
N_ACT = 3


def observation_size(cfg: dict) -> int:
    """Number of strategy observations: 7 (original) or 25 (motion-aware)."""
    version = cfg.get("strategy", {}).get("observation_version", 1)
    if version not in (1, 2):
        raise ValueError("strategy.observation_version must be 1 (legacy) or 2 (motion-aware)")
    return 7 if version == 1 else 25


def action_bounds(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of the shot actions (aim y, crossing height z, bounce depth)."""
    sc = cfg["strategy"]
    lo = np.array([-sc["y_max"], sc["z_range"][0], sc["d_range"][0]])
    hi = np.array([sc["y_max"], sc["z_range"][1], sc["d_range"][1]])
    return lo, hi


def features(pred, sign: float, cfg: dict, ctx: dict) -> np.ndarray:
    """Observation in the hitter's frame (see module docstring), roughly normalised to O(1)."""
    z_hit = cfg["hit"]["center"][2]
    base = np.array([
        sign * pred.pos[1] / 0.5,
        (pred.pos[2] - z_hit) / 0.1,
        sign * pred.vel[0] / 4.0,
        sign * pred.vel[1] / 1.0,
        pred.vel[2] / 4.0,
        ctx["own_rail"] / 0.5,
        -ctx["opp_rail"] / 0.5,           # opponent's rail coordinate expressed in the hitter's lateral axis
    ])
    if observation_size(cfg) == 7:
        return base
    q = np.asarray(ctx.get("own_q_normalized"), float)
    qd = np.asarray(ctx.get("own_qd_normalized"), float)
    if q.shape != (7,) or qd.shape != (7,):
        raise ValueError("Motion-aware observations require seven measured arm positions and velocities")
    scales = cfg["strategy"]["observation_scales"]
    out = np.r_[base, pred.t_rel / scales["time"], q, qd,
                ctx["own_rail_velocity"] / scales["rail_velocity"],
                -ctx["opp_rail_velocity"] / scales["rail_velocity"],
                ctx.get("recovery_remaining", 0.0) / scales["time"]]
    if not np.isfinite(out).all():
        raise ValueError("Strategy observations must be finite")
    return out


@dataclass
class LinearPolicy:
    """Linear tanh shot policy (CEM add-on and the cooperative baseline)."""
    theta: np.ndarray                    # (N_ACT * (N_OBS + 1),)
    lo: np.ndarray
    hi: np.ndarray

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        W = self.theta.reshape(N_ACT, N_OBS + 1)
        # The first seven features retain their meaning for the original CEM baseline.
        u = np.tanh(W[:, :N_OBS] @ np.asarray(obs)[:N_OBS] + W[:, N_OBS])
        return self.lo + (self.hi - self.lo) * (u + 1.0) / 2.0


def cooperative_theta(cfg: dict) -> np.ndarray:
    """Parameters that reproduce the hand-designed cooperative shot: aim at the opponent's nominal hit zone
    (y = 0, z = its nominal crossing height, the configured default bounce distance), ignoring the observation."""
    lo, hi = action_bounds(cfg)
    sc = cfg["strategy"]
    target = np.array([0.0, sc["coop_z"], sc["coop_d"]])
    u = np.clip(2 * (target - lo) / (hi - lo) - 1, -0.999, 0.999)
    theta = np.zeros((N_ACT, N_OBS + 1))
    theta[:, N_OBS] = np.arctanh(u)
    return theta.ravel()


@dataclass
class RandomPolicy:
    """Uniformly random shots (baseline opponent)."""
    lo: np.ndarray
    hi: np.ndarray
    rng: np.random.Generator

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(self.lo, self.hi)


@dataclass
class ExplorePolicy:
    """Data collection for the GPU game model: a base shot (None = uniform random) plus Gaussian noise of `noise` x the
    action range, and a uniformly random rail recovery target as 4th action."""
    base: object
    noise: float
    lo: np.ndarray
    hi: np.ndarray
    rec_range: tuple
    rng: np.random.Generator

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.base is None:
            a = self.rng.uniform(self.lo, self.hi)
        else:
            a = np.clip(self.base(obs) + self.noise * (self.hi - self.lo) * self.rng.standard_normal(3), self.lo, self.hi)
        return np.append(a, self.rng.uniform(*self.rec_range))


def make_policy(kind: str, cfg: dict, theta=None, seed: int = 0):
    """Build a strategy by name: linear, cooperative, random, ppo (trained network) or an exploration variant for
    data collection.
    """
    lo, hi = action_bounds(cfg)
    if kind == "linear":
        return LinearPolicy(np.asarray(theta, float), lo, hi)
    if kind == "cooperative":
        return LinearPolicy(cooperative_theta(cfg), lo, hi)
    if kind == "random":
        return RandomPolicy(lo, hi, np.random.default_rng(seed))
    if kind == "ppo":                     # theta = path of a trained policy (tt.ppo_policy), deterministic
        from tt.ppo_policy import load_policy
        return load_policy(theta, cfg, explore=False, seed=seed)
    if kind.startswith("explore_"):
        base = {"explore_random": None, "explore_coop": LinearPolicy(cooperative_theta(cfg), lo, hi),
                "explore_cem": None if theta is None else LinearPolicy(np.asarray(theta, float), lo, hi)}[kind]
        return ExplorePolicy(base, cfg["collect"]["noise"], lo, hi, tuple(cfg["strategy"]["recover_range"]),
                             np.random.default_rng(seed))
    raise ValueError(kind)


def play_point(cfg: dict, seed: int, pol_a, pol_b, max_hits: int) -> dict:
    """One point (serve = launcher ball to A). Winner = the player who did not fault; 'max hits' = draw."""
    from tt.rally2 import run_rally

    r = run_rally(cfg, seed, max_hits, strategies={"A": pol_a, "B": pol_b})
    if r.fault_by in ("A", "B"):
        winner = "B" if r.fault_by == "A" else "A"
    else:
        winner = None
    return dict(seed=seed, winner=winner, fault=r.fault, by=r.fault_by, hits=len(r.hits),
                controller_stats=r.controller_stats,
                fallbacks={k: v for k, v in (r.fallbacks or {}).items()},
                solve_logs={k: v for k, v in (r.solve_logs or {}).items()},
                decisions={k: [dict(t=float(x["t"]), obs=x["obs"].tolist(), act=x["act"].tolist(),
                                    executed_act=None if x.get("executed_act") is None else x["executed_act"].tolist(),
                                    adjustment_reason=x.get("adjustment_reason"),
                                    fallback=bool(x["fallback"])) for x in v] for k, v in (r.decisions or {}).items()},
                hit_log=[(who, float(ev.t)) for who, ev in r.hits],
                rail_ready=float(r.logs["q_A"][0, 0]) if r.logs["q_A"].shape[1] > 7 else 0.0)
