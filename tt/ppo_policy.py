"""Self-play v2 policy: actor-critic network for the shot strategy (PyTorch).

Block: extra credit, RL — the policy network (actor-critic) and its loader for the full simulator.

Actor: o (7 legacy or 25 motion-aware features) -> MLP -> Beta(alpha, beta) per action dimension, u in (0, 1)^4,
action = lo + (hi - lo) u with the 4 actions (y_c, z_c, d_b, rail recovery target) in the hitter's frame. A Beta
keeps every sampled action inside its physical range. Critic: o -> V(o), the expected point result (+1 win, -1 loss).
load_policy() wraps a trained network as a strategy callable for the full rally (tt.rally2), on CPU.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from tt.selfplay_data import N_ACT


def mlp(n_in, hidden, n_out):
    """Two-hidden-layer tanh MLP."""
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out))


class ActorCritic(nn.Module):
    """PPO actor-critic: Beta distribution over the 4 normalised shot actions in [0, 1] and a value head;
    observations normalised with stored mean/std.
    """
    def __init__(self, obs_mean, obs_std, act_lo, act_hi, hidden: int = 256):
        super().__init__()
        self.n_obs = int(np.asarray(obs_mean).size)
        self.pi = mlp(self.n_obs, hidden, 2 * N_ACT)
        self.v = mlp(self.n_obs, hidden, 1)
        for name, x in (("obs_mean", obs_mean), ("obs_std", obs_std), ("act_lo", act_lo), ("act_hi", act_hi)):
            self.register_buffer(name, torch.as_tensor(np.asarray(x), dtype=torch.float32))
        self.hidden = hidden

    def initialize_mean(self, action, concentration: float) -> None:
        """Start the Beta actor at a known cooperative action, without changing its critic."""
        if not np.isfinite(concentration) or concentration <= 2:
            raise ValueError("Initial Beta concentration must be finite and greater than two")
        with torch.no_grad():
            target = torch.as_tensor(action, dtype=self.act_lo.dtype, device=self.act_lo.device)
            u = (target - self.act_lo) / (self.act_hi - self.act_lo)
            if not bool(((u > 0) & (u < 1)).all()):
                raise ValueError("Cooperative initialization must lie strictly inside the action bounds")
            total = torch.maximum(torch.full_like(u, concentration), 2 / torch.minimum(u, 1 - u))
            alpha, beta = total * u, total * (1 - u)
            positive = torch.cat([alpha - 1, beta - 1])
            bias = positive + torch.log(-torch.expm1(-positive))  # stable inverse softplus
            self.pi[-1].weight.zero_()
            self.pi[-1].bias.copy_(bias)

    def _o(self, obs):
        return (obs - self.obs_mean) / self.obs_std

    def dist(self, obs):
        """Action distribution: independent Beta(a, b) per action, a, b = softplus(.) + 1."""
        out = self.pi(self._o(obs))
        a = nn.functional.softplus(out[..., :N_ACT]) + 1.0
        b = nn.functional.softplus(out[..., N_ACT:]) + 1.0
        return torch.distributions.Beta(a, b)

    def value(self, obs):
        """State value V(obs)."""
        return self.v(self._o(obs)).squeeze(-1)

    def to_action(self, u):
        """Map normalised actions u in [0, 1] to physical shot parameters."""
        return self.act_lo + (self.act_hi - self.act_lo) * u

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        """u in (0, 1)^4 (sampled with torch's global RNG, or the Beta mean when deterministic)."""
        d = self.dist(obs)
        return d.mean if deterministic else d.sample().clamp(1e-4, 1 - 1e-4)


def save_policy(ac: ActorCritic, path, extra: dict | None = None) -> None:
    """Save the actor-critic weights and size (+ metadata)."""
    torch.save(dict(state=ac.state_dict(), hidden=ac.hidden, extra=extra or {}), path)


def load_actor_critic(path, device="cpu") -> ActorCritic:
    """Load a saved actor-critic (evaluation mode)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    s = ck["state"]
    ac = ActorCritic(s["obs_mean"].cpu().numpy(), s["obs_std"].cpu().numpy(), s["act_lo"].cpu().numpy(),
                     s["act_hi"].cpu().numpy(), ck["hidden"])
    ac.load_state_dict(s)
    return ac.to(device).eval()


class TorchStrategy:
    """Strategy callable: the checkpoint's observation schema -> four action values on CPU."""

    def __init__(self, ac: ActorCritic, explore: bool, seed: int):
        self.ac, self.explore = ac, explore
        self.rng = np.random.default_rng(seed)       # exploration samples are seeded (reproducible data rounds)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if np.asarray(obs).shape != (self.ac.n_obs,):
            raise ValueError(f"Policy expects {self.ac.n_obs} observation features; recollect/retrain for the new schema")
        o = torch.as_tensor(np.asarray(obs, np.float32)).unsqueeze(0)
        with torch.no_grad():
            d = self.ac.dist(o)
            if self.explore:
                u = np.clip(self.rng.beta(d.concentration1.numpy()[0], d.concentration0.numpy()[0]), 1e-4, 1 - 1e-4)
            else:
                u = d.mean.numpy()[0]
            lo, hi = self.ac.act_lo.numpy(), self.ac.act_hi.numpy()
        return (lo + (hi - lo) * u).astype(float)


def load_policy(path, cfg: dict | None = None, explore: bool = False, seed: int = 0) -> TorchStrategy:
    """Load a trained policy as a shot strategy for the full simulator (CPU); checks that the observation size
    matches the configuration.
    """
    torch.set_num_threads(1)
    ac = load_actor_critic(path, "cpu")
    if cfg is not None:
        from tt.strategy import observation_size
        if ac.n_obs != observation_size(cfg):
            raise ValueError("Policy observation schema does not match the configuration; retrain on new transitions")
    return TorchStrategy(ac, explore, seed)
