"""Evaluate seeded two-robot MPC rallies and save raw trials, provenance, CSV, JSON, plots and a report.

Example: python scripts/two_robot_rally.py --rallies 50 --max-hits 30 --target-hits 20 --workers 4
Use --resume to reuse matching successful trial files; execution errors are retried.
Rallies use true ball states. Synchronous simulation pauses while the MPC solves.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
from pathlib import Path  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt.config import REPO, RESULTS, load_config  # noqa: E402
from tt.evaluation import experiment_metadata, json_value, summarize_rallies, write_json  # noqa: E402

RALLY2_CONFIG = REPO / "config" / "rally2.yaml"


def positive_int(value):
    """argparse type: an integer > 0."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    """argparse type: an integer ≥ 0."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def positive_float(value):
    """argparse type: a finite float > 0."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return number


def rally(args):
    """One worker; return failures as explicit error trials, never as physical faults or draws."""
    cfg, seed, cap, log_path = args
    t0 = time.perf_counter()
    try:
        from tt.rally2 import run_rally

        r = run_rally(cfg, seed, cap)
        L = r.logs
        x_mid = cfg["table"]["near_edge_x"] + cfg["table"]["length"] / 2
        spin_pairs = []
        for who, event in r.hits:
            shots = [s for s in r.shots[who] if abs(s.t_hit - event.t) < 0.05]
            horizontal = np.array([event.v_out[0], event.v_out[1], 0.0])
            if shots and np.linalg.norm(horizontal) > 0:
                axis = np.cross([0, 0, 1], horizontal / np.linalg.norm(horizontal))
                spin_pairs.append((shots[-1].spin_cmd, float(event.w_out @ axis)))
        margins = np.min([np.minimum(L[f"q_{k}"] - r.q_lo, r.q_hi - L[f"q_{k}"]).min(axis=0)
                          for k in "AB"], axis=0)
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(log_path, **L, planning_ticks=np.asarray(r.planning_times or []).reshape(-1, 2),
                                hit_player=np.array([k for k, _ in r.hits], dtype="U1"),
                                hit_t=np.array([e.t for _, e in r.hits]),
                                hit_pos=np.array([e.pos for _, e in r.hits]).reshape(-1, 3),
                                bounce_t=np.array([e.t for e in r.bounces]),
                                bounce_pos=np.array([e.pos for e in r.bounces]).reshape(-1, 3))
        return json_value(dict(
            seed=seed, hits=len(r.hits), fault=r.fault, by=r.fault_by, error=None,
            wall=time.perf_counter() - t0, sim_time=float(L["t"][-1]), log_path=log_path,
            spin_pairs=spin_pairs, downgrades=sum((r.spin_downgrades or {}).values()),
            hit_y=[e.pos[1] for _, e in r.hits], hit_z=[e.pos[2] for _, e in r.hits],
            bounce_dists=[abs(e.pos[0] - x_mid) for e in r.bounces],
            solve_times=[v for values in r.solve_times.values() for v in values],
            planning_times=[dt for _, dt in (r.planning_times or [])],
            solve_log=[v for k in sorted(r.solve_logs or {}) for v in r.solve_logs[k]],
            controller_stats=getattr(r, "controller_stats", None),
            tilts=[s.tilt_off_deg for values in r.shots.values() for s in values],
            speeds=[s.speed for values in r.shots.values() for s in values],
            peak_tau=np.max([np.abs(L[f"tau_{k}"]).max(axis=0) for k in "AB"], axis=0) / r.tau_max,
            saturated=bool(L["sat_A"].any() or L["sat_B"].any()), joint_margins=margins,
            rail_range=[float(L[f"q_{k}"][:, 0].min()) for k in "AB"] +
                       [float(L[f"q_{k}"][:, 0].max()) for k in "AB"]
                       if cfg["robot"].get("rail", {}).get("enabled", False) else None))
    except Exception:
        return dict(seed=seed, hits=None, fault="error", by=None, error=traceback.format_exc(),
                    wall=time.perf_counter() - t0)


def _fmt(value, scale=1.0):
    return "n/a" if value is None else f"{scale * value:.3g}"


def markdown(summary, metadata, tag):
    """Report text: rally lengths, endings, bounce positions, MPC convergence and timing, torques."""
    s = summary
    rate = s["reached_target"]
    lo, hi = rate["wilson_95"]
    rows = [
        ("trials / completed / execution errors", f"{s['trials']} / {s['completed']} / {s['errors']}"),
        ("observed hits: mean / median / min / max", " / ".join(_fmt(s["observed_hits"][k])
                                                              for k in ("mean", "median", "min", "max"))),
        (f"reached {s['target_hits']} hits (95% Wilson interval)",
         f"{rate['count']}/{rate['trials']} ({100 * rate['fraction']:.1f}%; {100 * lo:.1f}-{100 * hi:.1f}%)"),
        (f"reached the {s['hit_cap']}-hit cap", f"{s['reached_cap']['count']}/{s['trials']}"),
        ("endings", ", ".join(f"{k}: {v}" for k, v in s["endings"].items())),
        ("bounce distance past net: mean / std [m]", " / ".join(_fmt(s["bounce_distance_m"][k]) for k in ("mean", "std"))),
        ("impact height: mean / std [m]", " / ".join(_fmt(s["hit_height_m"][k]) for k in ("mean", "std"))),
        ("impact lateral y: min / max / std [m]", " / ".join(_fmt(s["hit_lateral_m"][k]) for k in ("min", "max", "std"))),
        ("planned paddle normal tilt: median / max [deg]", " / ".join(_fmt(s["tilt_deg"][k]) for k in ("median", "max"))),
        ("planned paddle normal speed: median [m/s]", _fmt(s["paddle_normal_speed_m_s"]["median"])),
        ("configured impact problem converged / total solves", f"{s['exact_solves']}/{s['total_solves']}"),
        ("adopted best-effort plans", s["adopted_best_effort"]),
        ("adaptive controller counters (both players)", s.get("controller_stats", {})),
        ("failed solve status", ", ".join(f"{k}: {v}" for k, v in s["failed_solve_status"].items()) or "none"),
        ("worst peak torque / limit per joint", s["peak_tau_fraction"]),
        ("trials with torque saturation", s["saturated_trials"]),
        ("minimum margin per joint [m for rail, rad for revolute joints]", s["joint_margin_min"]),
        ("simulation time / wall time per trial, mean [s]", _fmt(s["simulation_time_s"]["mean"]) + " / " + _fmt(s["wall_time_s"]["mean"])),
    ]
    for label, key in (("MPC solve", "solver_time_s"), ("both players' planning tick", "planning_tick_s")):
        stat = s[key]
        rows.extend([(f"{label}: median / p95 / max [ms]", " / ".join(_fmt(stat[k], 1000) for k in ("median", "p95", "max"))),
                     (f"{label}: over {_fmt(stat['budget_s'], 1000)} ms budget / measured calls",
                      f"{stat['over_budget']}/{stat['count']}")])
    return "\n".join([
        f"# {tag}: two-robot cooperative rally", "",
        f"Config: {metadata['config_path']}. True ball states; launcher serves to A. "
        "A legal hit follows exactly one bounce on the receiving half.", "",
        "Hit statistics describe completed executions at the evaluation cap; execution errors remain in the "
        "success-rate denominator. Cap and time-limit endings are truncated observations, not physical failures. "
        "Confidence intervals use trials, not individual hits.", "", metadata["timing_note"], "",
        "| Metric | Value |", "|---|---|", *[f"| {k} | {v} |" for k, v in rows], "",
        f"Resolved parameters, versions and source fingerprints: `{tag}_evaluation.json`. "
        f"Individual trials: `{tag}_runs/`. Tabular trials: `{tag}_trials.csv`.", ""])


def plot(runs, cap, path):
    """Histograms of rally length, bounce distance past the net and MPC solve time [ms]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    good = [r for r in runs if not r.get("error")]
    series = [[r["hits"] for r in good], [v for r in good for v in r.get("bounce_dists", [])],
              [1000 * v for r in good for v in r.get("solve_times", []) if v is not None]]
    titles = ["Observed rally length (capped)", "Table bounce locations", "MPC solve time"]
    labels = ["hits", "distance past net [m]", "solve time [ms]"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for i, (ax, values) in enumerate(zip(axes, series)):
        if values:
            ax.hist(values, bins=np.arange(cap + 2) - 0.5 if i == 0 else 40)
        else:
            ax.text(0.5, 0.5, "No observations", ha="center", transform=ax.transAxes)
        ax.set(title=titles[i], xlabel=labels[i], ylabel="count")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    """CLI: seeded two-robot rallies (resumable), with JSON/CSV/plot/report outputs and an optional video, snapshot
    or viewer preview. Returns the exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=RALLY2_CONFIG)
    for name in ("rallies", "max-hits", "target-hits", "workers"):
        ap.add_argument("--" + name, type=positive_int)
    ap.add_argument("--seed-start", type=nonnegative_int, default=0)
    ap.add_argument("--output-dir", type=Path, default=RESULTS)
    ap.add_argument("--tag", default="e2")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-logs", action="store_true", help="save per-step NPZ signals and contact events for every trial")
    ap.add_argument("--min-success-rate", type=float, help="exit with failure if fewer than this fraction reach target hits")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--video-seed", type=nonnegative_int, default=0)
    ap.add_argument("--video-hits", type=positive_int, default=12)
    ap.add_argument("--slowmo", type=positive_float, default=1.0)
    ap.add_argument("--skip-stats", action="store_true", help="only run a video/viewer/snapshot preview")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag):
        ap.error("--tag must be a file name containing letters, digits, underscores, dots or hyphens")
    if args.min_success_rate is not None and not 0 <= args.min_success_rate <= 1:
        ap.error("--min-success-rate must be between zero and one")
    cfg = load_config(args.config)
    if not cfg.get("opponent", {}).get("enabled", False):
        ap.error("two-robot evaluation requires opponent.enabled: true")
    ec = cfg["e2"]
    n, cap = args.rallies or ec["rallies"], args.max_hits or ec["max_hits"]
    target = args.target_hits if args.target_hits is not None else cap
    if n <= 0 or cap <= 0 or not 0 < target <= cap:
        ap.error("require positive rallies, max hits, and target hits <= max hits")
    if args.skip_stats and not (args.video or args.viewer or args.snapshot):
        ap.error("--skip-stats requires --video, --viewer or --snapshot")
    exit_code = 0
    if not args.skip_stats:
        requested = args.workers if args.workers is not None else min(ec["workers"], os.cpu_count() or 1)
        if requested <= 0:
            ap.error("worker count must be positive")
        out = args.output_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        meta = experiment_metadata(cfg, args.config, REPO, cap, requested)
        meta.update(seed_start=args.seed_start, trials=n, target_hits=target,
                    minimum_success_rate=args.min_success_rate, ball_state_used="true")
        run_dir = out / f"{args.tag}_runs"
        records, jobs = {}, []
        for seed in range(args.seed_start, args.seed_start + n):
            cache = run_dir / f"seed_{seed:06d}.json"
            if args.resume and cache.exists():
                old = json.loads(cache.read_text(encoding="utf-8"))
                if old.get("fingerprint") != meta["fingerprint"]:
                    ap.error(f"cannot resume {cache}: parameters, source or dependency versions changed; use a new --tag")
                record = old["run"]
                if record.get("seed") != seed:
                    ap.error(f"cached seed does not match its file name: {cache}")
                if not record.get("error") and (not args.save_logs or
                                                (record.get("log_path") and Path(record["log_path"]).is_file())):
                    records[seed] = record
                    continue
            log_path = run_dir / f"seed_{seed:06d}.npz" if args.save_logs else None
            jobs.append((cfg, seed, cap, log_path))

        workers = min(requested, len(jobs)) if jobs else 0
        meta["workers_used_for_new_trials"] = workers

        def save(record):
            """Store one finished rally record (JSON per seed) and print a one-line result."""
            records[record["seed"]] = record
            write_json(run_dir / f"seed_{record['seed']:06d}.json", dict(fingerprint=meta["fingerprint"], run=record))
            print(f"seed {record['seed']}: {record.get('hits')} hits, {record['fault']}", flush=True)

        if workers == 1:
            for job in jobs:
                save(rally(job))
        elif workers > 1:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                futures = {ex.submit(rally, job): job[1] for job in jobs}
                for future in as_completed(futures):
                    try:
                        record = future.result()
                    except Exception:
                        record = dict(seed=futures[future], hits=None, fault="error", by=None,
                                      error=traceback.format_exc(), wall=None)
                    save(record)
        runs = [records[s] for s in sorted(records)]
        summary = summarize_rallies(runs, cap, target, cfg["mpc"]["period"], cfg["juggle"]["planner_period"])
        exit_code = int(summary["errors"] > 0 or (args.min_success_rate is not None and
                                                summary["reached_target"]["fraction"] < args.min_success_rate))
        write_json(out / f"{args.tag}_evaluation.json", dict(metadata=meta, summary=summary, runs=runs))
        with (out / f"{args.tag}_trials.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["seed", "hits", "fault", "by", "sim_time", "wall", "saturated", "error"]
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(runs)
        report = markdown(summary, meta, args.tag)
        (out / f"{args.tag}_summary.md").write_text(report, encoding="utf-8")
        plot(runs, cap, out / f"{args.tag}_rally.png")
        print(report)
    if args.video or args.viewer or args.snapshot:
        from tt.rally2 import run_rally
        r = run_rally(cfg, args.video_seed, args.video_hits, video=args.video, viewer=args.viewer,
                      slowmo=args.slowmo, snapshot=args.snapshot)
        print(f"preview: {len(r.hits)} hits, ended by '{r.fault}'")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
