"""Controller/data compatibility and full-simulation match scoring, without torch or MuJoCo.

Block: extra credit, RL / M9 — data-compatibility signature and match scoring.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
import json

import numpy as np

from tt.config import REPO
from tt.evaluation import wilson_interval
from tt.strategy import observation_size


def controller_signature(cfg: dict) -> str:
    """Hash of everything that defines the game the data come from (physics/controller config, observation and
    action spaces, package versions, controller source code); data and models from another controller are
    refused.
    """
    sections = ("physics", "robot", "paddle", "ball", "aero", "contact", "table", "hit", "ready_pose",
                "planner", "control", "shot", "rally", "mpc", "coop", "opponent", "mismatch")
    parameters = {name: cfg.get(name) for name in sections}
    parameters["observation_size"] = observation_size(cfg)
    parameters["observation_scales"] = cfg.get("strategy", {}).get("observation_scales")
    parameters["action_ranges"] = {name: cfg.get("strategy", {}).get(name)
                                   for name in ("y_max", "z_range", "d_range", "recover_range")}
    versions = {}
    for name in ("mujoco", "openarm-mujoco", "casadi", "numpy", "scipy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    parameters["versions"] = versions
    digest = hashlib.sha256(json.dumps(parameters, sort_keys=True, allow_nan=False).encode())
    for name in ("rally2", "rally_player", "rally", "mpc", "predictor", "shot", "contact", "model", "aero",
                 "control", "kinematics", "fk_casadi", "trajectory", "feasibility", "strategy", "sim", "selfplay_data"):
        path = REPO / "tt" / f"{name}.py"
        digest.update(name.encode() + b"\0" + path.read_bytes())
    for path in sorted((REPO / "assets").rglob("*.xml")):
        digest.update(str(path.relative_to(REPO)).encode() + path.read_bytes())
    return digest.hexdigest()


def require_compatible(stored: str | None, cfg: dict, label: str) -> None:
    """Raise if stored data / a model was recorded with a different controller signature."""
    modern = observation_size(cfg) != 7 or cfg.get("rally", {}).get("adaptation", {}).get("enabled", False)
    if stored is None and not modern:
        return                              # original unversioned legacy checkpoints remain usable
    if stored != controller_signature(cfg):
        raise ValueError(f"{label} was recorded with a different or unversioned controller. "
                         "Collect new transitions and retrain for this configuration; do not mix controller versions.")


def match_statistics(results: list[dict]) -> dict:
    """Wins, losses, draws, errors and score of a match (sides alternate point by point)."""
    wins = losses = draws = errors = truncated = 0
    hits = []
    for i, result in enumerate(results):
        fault = str(result.get("fault", ""))
        if fault.startswith("error"):
            errors += 1
            continue
        winner = result.get("winner")
        if winner is None and fault != "max hits":
            truncated += 1
            continue
        hits.append(result["hits"])
        if winner is None:
            draws += 1
        elif winner == ("A" if i % 2 == 0 else "B"):
            wins += 1
        else:
            losses += 1
    n = len(results)
    return dict(trials=n, wins=wins, losses=losses, draws=draws, errors=errors, truncated=truncated,
                mean_hits=float(np.mean(hits)) if hits else None,
                score=(wins + 0.5 * draws) / n if n else None,
                win_fraction=wins / n if n else None, win_wilson_95=wilson_interval(wins, n),
                eligible_for_selection=bool(n and errors == 0 and truncated == 0))
