"""Joint reference trajectories, independent of the physics engine.

Block: M7 (planner) — quintic joint trajectories used by the juggler and the rally return.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Quintic:
    """q(t) = sum_k c_k (t - t0)^k on [t0, t0 + T], vectorised over joints (c has shape (6, n))."""

    t0: float
    T: float
    c: np.ndarray

    @classmethod
    def fit(cls, t0, T, q0, v0, a0, q1, v1, a1) -> "Quintic":
        """Quintic per joint matching position, velocity and acceleration at both ends (closed form)."""
        q0, v0, a0, q1, v1, a1 = (np.asarray(x, float) for x in (q0, v0, a0, q1, v1, a1))
        dq = q1 - q0
        c3 = (20 * dq - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T ** 2) / (2 * T ** 3)
        c4 = (-30 * dq + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T ** 2) / (2 * T ** 4)
        c5 = (12 * dq - 6 * (v1 + v0) * T - (a0 - a1) * T ** 2) / (2 * T ** 5)
        return cls(t0, T, np.vstack([q0, v0, a0 / 2, c3, c4, c5]))

    def __call__(self, t: float):
        s = min(max(t - self.t0, 0.0), self.T)
        c = self.c
        q = c[0] + s * (c[1] + s * (c[2] + s * (c[3] + s * (c[4] + s * c[5]))))
        qd = c[1] + s * (2 * c[2] + s * (3 * c[3] + s * (4 * c[4] + s * 5 * c[5])))
        qdd = 2 * c[2] + s * (6 * c[3] + s * (12 * c[4] + s * 20 * c[5]))
        return q, qd, qdd

    @property
    def t1(self) -> float:
        """End time of the segment."""
        return self.t0 + self.T


class JointTrajectory:
    """Piecewise quintic; before the first segment / after the last it holds the end state at rest."""

    def __init__(self, segments: list[Quintic]):
        self.segments = segments

    def __call__(self, t: float):
        for seg in self.segments:
            if t <= seg.t1:
                return seg(t)
        q, _, _ = self.segments[-1](self.segments[-1].t1)
        return q, np.zeros_like(q), np.zeros_like(q)

    @property
    def t_end(self) -> float:
        """End time of the last segment."""
        return self.segments[-1].t1
