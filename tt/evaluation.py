"""Reproducible, failure-aware rally statistics, independent of the physics engine.

Block: M9 (evaluation) for the two-robot rally experiments.

Trials, rather than individual correlated hits, are the unit of replication.
Hit counts are observed at the configured cap; they are not estimates of an
uncapped mean rally lifetime. Missing measurements are None in strict JSON.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import platform
from statistics import NormalDist
import subprocess
import tempfile

import numpy as np


def json_value(value):
    """Convert numpy values and missing/nonfinite measurements to portable JSON."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value) -> None:
    """Replace a complete JSON file atomically; a failed run cannot leave half a cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_value(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(text)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def describe(values) -> dict:
    """Count, missing, mean, std, median and range of the finite values (None when empty)."""
    a = np.asarray(values, dtype=float).reshape(-1)
    good = a[np.isfinite(a)]
    return dict(count=int(good.size), missing=int(a.size - good.size),
                mean=float(good.mean()) if good.size else None,
                std=float(good.std()) if good.size else None,
                median=float(np.median(good)) if good.size else None,
                p95=float(np.percentile(good, 95)) if good.size else None,
                min=float(good.min()) if good.size else None,
                max=float(good.max()) if good.size else None)


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> list | None:
    """Two-sided Wilson score interval for independent Bernoulli trials."""
    if not 0 <= successes <= trials or not 0 < confidence < 1:
        raise ValueError("Require 0 <= successes <= trials and 0 < confidence < 1")
    if trials == 0:
        return None
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    den = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / den
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _pool(runs: list[dict], key: str) -> np.ndarray:
    parts = [np.asarray(r[key], dtype=float).reshape(-1) for r in runs if r.get(key) is not None]
    return np.concatenate(parts) if parts else np.empty(0)


def timing_stats(values, budget: float) -> dict:
    """describe() plus how many values exceed a time budget [s] (e.g. MPC solves vs the 50 Hz period)."""
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Timing budget must be positive and finite")
    a = np.asarray(values, dtype=float).reshape(-1)
    good = a[np.isfinite(a)]
    result = describe(a)
    result.update(budget_s=float(budget), over_budget=int((good > budget).sum()),
                  over_budget_fraction=float((good > budget).mean()) if good.size else None)
    return result


def summarize_rallies(runs: list[dict], cap: int, target: int, mpc_period: float, planner_period: float) -> dict:
    """Keep execution errors in the success denominator; keep their unknown physics metrics missing."""
    if not runs or not 0 < target <= cap:
        raise ValueError("Require at least one trial and 0 < target <= cap")
    seeds = [r["seed"] for r in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation seeds must be unique")
    completed = [r for r in runs if not r.get("error")]
    if any(not isinstance(r["hits"], (int, np.integer)) or not 0 <= r["hits"] <= cap for r in completed):
        raise ValueError("Observed hits must be integers between zero and the evaluation cap")
    n = len(runs)

    def rate(k):
        """Count, fraction and 95% Wilson interval of k successes out of n trials."""
        return dict(count=int(k), trials=n, fraction=k / n, wilson_95=wilson_interval(k, n))

    solve_log = [entry for r in completed for entry in r.get("solve_log", [])]
    failed = [entry for entry in solve_log if not entry[0]]
    torques = [r["peak_tau"] for r in completed if r.get("peak_tau") is not None]
    margins = [r["joint_margins"] for r in completed if r.get("joint_margins") is not None]
    controller_counts = Counter()
    for run in completed:
        for counts in (run.get("controller_stats") or {}).values():
            controller_counts.update(counts)
    return dict(
        trials=n, completed=len(completed), errors=n - len(completed), hit_cap=cap, target_hits=target,
        observed_hits=describe([r["hits"] for r in completed]),
        reached_cap=rate(sum(r["fault"] == "max hits" and r["hits"] == cap for r in completed)),
        reached_target=rate(sum(r["hits"] >= target for r in completed)),
        endings=dict(sorted(Counter(r["fault"] for r in runs).items())),
        total_hits=sum(r["hits"] for r in completed),
        bounce_distance_m=describe(_pool(completed, "bounce_dists")),
        hit_height_m=describe(_pool(completed, "hit_z")),
        hit_lateral_m=describe(_pool(completed, "hit_y")),
        tilt_deg=describe(_pool(completed, "tilts")),
        paddle_normal_speed_m_s=describe(_pool(completed, "speeds")),
        solver_time_s=timing_stats(_pool(completed, "solve_times"), mpc_period),
        planning_tick_s=timing_stats(_pool(completed, "planning_times"), planner_period),
        exact_solves=sum(bool(entry[0]) for entry in solve_log), total_solves=len(solve_log),
        adopted_best_effort=sum(bool(e[1] and e[2]) for e in failed),
        controller_stats=dict(controller_counts),
        failed_solve_status=dict(sorted(Counter(e[3].replace("best effort after ", "") for e in failed).items())),
        peak_tau_fraction=np.max(torques, axis=0).tolist() if torques else None,
        joint_margin_min=np.min(margins, axis=0).tolist() if margins else None,
        saturated_trials=sum(bool(r.get("saturated")) for r in completed),
        simulation_time_s=describe([r["sim_time"] for r in completed]),
        wall_time_s=describe([r["wall"] for r in completed]),
        simulation_to_wall_ratio=describe([r["sim_time"] / r["wall"] for r in completed if r["wall"] > 0]),
    )


def paired_comparison(baseline: list[dict], changed: list[dict], target: int) -> dict:
    """Compare the same serves; execution errors do not turn into zero-hit physical trials."""
    if target <= 0:
        raise ValueError("Target hits must be positive")
    a, b = {r["seed"]: r for r in baseline}, {r["seed"]: r for r in changed}
    if len(a) != len(baseline) or len(b) != len(changed):
        raise ValueError("Each condition must have unique evaluation seeds")
    common = sorted(a.keys() & b.keys())
    good = [s for s in common if not a[s].get("error") and not b[s].get("error")]
    outcomes = Counter((a[s]["hits"] >= target, b[s]["hits"] >= target) for s in good)
    return dict(paired_trials=len(common), complete_pairs=len(good), error_pairs=len(common) - len(good),
                unmatched_seeds=sorted(a.keys() ^ b.keys()),
                both_reached=outcomes[(True, True)], only_baseline_reached=outcomes[(True, False)],
                only_changed_reached=outcomes[(False, True)], neither_reached=outcomes[(False, False)],
                mean_observed_hit_difference=float(np.mean([b[s]["hits"] - a[s]["hits"] for s in good])) if good else None)


def experiment_metadata(cfg: dict, config_path: Path, repo: Path, cap: int, workers: int = 1) -> dict:
    """Fingerprint effective parameters, implementation, and installed numerical dependencies for resume."""
    def digest(value):
        """SHA-256 of a JSON-serialised value (stable key order)."""
        return hashlib.sha256(json.dumps(json_value(value), sort_keys=True, allow_nan=False).encode()).hexdigest()

    source = hashlib.sha256()
    paths = sorted([*(repo / "tt").rglob("*.py"), *(repo / "scripts").rglob("*.py"),
                    *(repo / "assets").rglob("*.xml"), *repo.glob("run_demo.py")])
    for path in paths:
        source.update(str(path.relative_to(repo)).encode() + b"\0" + path.read_bytes() + b"\0")
    versions = {}
    for name in ("numpy", "scipy", "mujoco", "openarm-mujoco", "casadi", "PyYAML"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None

    def git(*args):
        """Output of a git command in the repository, or None if git is unavailable."""
        try:
            p = subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, timeout=5)
            return p.stdout.strip() if p.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    source_hash = source.hexdigest()
    runtime = dict(python=platform.python_version(), platform=platform.platform(),
                   processor=platform.processor(), workers=workers)
    fingerprint = digest(dict(config=cfg, source=source_hash, versions=versions, hit_cap=cap, runtime=runtime))
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), config_path=str(config_path.resolve()),
                resolved_config=json_value(cfg), config_sha256=digest(cfg), source_sha256=source_hash,
                fingerprint=fingerprint, git_commit=git("rev-parse", "HEAD"),
                git_status=git("status", "--porcelain"), versions=versions,
                **runtime,
                timing_note="Synchronous simulation: physics pauses during planning. Wall timings are diagnostic, "
                            "not a claim of real-time execution or a simulation of solver latency.")
