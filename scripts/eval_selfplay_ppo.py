"""Self-play v2, step 4: evaluate a trained PPO strategy in the FULL rally (MuJoCo + MPC, CPU) and next to the
game model's prediction for the same matches.

Matches of selfplay.eval_points points with the evaluation seeds of scripts/selfplay_es.py
(9,000,000 + j), sides alternating, point cap selfplay.max_hits (draw). Writes results/selfplay_ppo_<tag>_summary.md.

Usage:
    python scripts/eval_selfplay_ppo.py --policy results/selfplay_gpu/ppo_r1/policy.pt --model results/selfplay_gpu/game_model_r1.pt --tag r1
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tt.evaluation import write_json
from tt.selfplay_protocol import controller_signature, match_statistics, require_compatible
from tt.config import REPO, RESULTS, load_config  # noqa: E402
from tt.mpc import solve_stat_rows  # noqa: E402

CFG = REPO / "config" / "selfplay_ppo.yaml"


def model_prediction(model_path, policy_path, cfg, opponents, n=8192, seed=0):
    """Win/draw/loss of the policy against each opponent predicted by the game model (n points on GPU if available),
    for comparison with the full simulator.
    """
    import torch

    from tt.game_model import load_model
    from tt.ppo_policy import load_actor_critic
    from tt.selfplay_ppo import League, evaluate_in_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(model_path, dev)
    require_compatible(model.extra.get("controller_signature"), cfg, "Game model")
    ac = load_actor_critic(policy_path, dev)
    so = torch.as_tensor(np.asarray(model.extra["serve_obs"], np.float32), device=dev)
    sr = torch.as_tensor(np.asarray(model.extra["serve_r"], np.float32), device=dev)
    league = League(ac, cfg, np.load(RESULTS / "rl" / "theta.npy"), float(np.median(model.extra["serve_r"])), dev)
    return evaluate_in_model(model, league, cfg, so, sr, opponents, np.random.default_rng(seed), n)


def fault_rates(res) -> tuple:
    """Errors per ball received for X and Y (X is robot A in even-numbered points): (errors, balls) each.
    A player receives the serve (robot A) and every opponent hit, except the last hit of a point that ended at the cap
    or by that hitter's own fault (net / out / short: the ball never had to be played). An error is any fault by the
    player while playing a ball it received (missed, double bounce, or its own shot into the net / out / short)."""
    f = {"X": 0, "Y": 0}
    balls = {"X": 0, "Y": 0}
    for j, r in enumerate(res):
        if str(r.get("fault", "")).startswith("error"):
            continue
        side = {"A": "X", "B": "Y"} if j % 2 == 0 else {"A": "Y", "B": "X"}
        hits = r.get("hit_log", [])
        balls[side["A"]] += 1                                          # the serve
        for who, _ in hits:
            balls[side["B" if who == "A" else "A"]] += 1
        last = hits[-1][0] if hits else None
        if last is not None and (r.get("fault") == "max hits" or r.get("by") == last):
            balls[side["B" if last == "A" else "A"]] -= 1              # that ball was never played
        if r.get("by") in ("A", "B"):
            f[side[r["by"]]] += 1
    return (f["X"], balls["X"]), (f["Y"], balls["Y"])


def main(argv=None) -> int:
    """CLI: play --points full-simulator points against cooperative, random and CEM opponents (plus the cooperative-
    vs-cooperative control) and write selfplay_ppo_<tag>_eval.json / _summary.md.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CFG)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed-start", type=int, default=9_000_000)
    ap.add_argument("--output-dir", type=Path, default=RESULTS)
    ap.add_argument("--skip-baseline", action="store_true", help="omit the cooperative/cooperative checkpoint control")
    args = ap.parse_args(argv)
    import selfplay_es as se

    cfg = load_config(args.config)
    sp = cfg["selfplay"]
    n, cap = args.points if args.points is not None else sp["eval_points"], sp["max_hits"]
    workers = args.workers if args.workers is not None else sp["workers"]
    if n <= 0 or workers <= 0 or args.seed_start < 0:
        ap.error("points/workers must be positive and seed-start nonnegative")
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        ap.error("tag must be a simple file name")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    theta = np.load(RESULTS / "rl" / "theta.npy")
    ppo = ("ppo", str(args.policy.resolve()))
    matches = [("PPO vs cooperative", ppo, ("cooperative", None), "cooperative"),
               ("PPO vs random", ppo, ("random", None), "random"),
               ("PPO vs CEM (legacy strategy)", ppo, ("linear", theta), "cem")]
    if not args.skip_baseline:
        matches.append(("cooperative vs cooperative", ("cooperative", None), ("cooperative", None), None))
    prediction = model_prediction(args.model, args.policy, cfg, [m[3] for m in matches if m[3]]) if args.model else {}
    results, mpc_rows = [], []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(min(workers, n)) as ex:
        for name, x, y, key in matches:
            _, _, _, _, records = se.match(ex, args.config, x, y, n, args.seed_start, cap)
            stats = match_statistics(records)
            fx, fy = fault_rates(records)
            results.append(dict(name=name, **stats, model_prediction=prediction.get(key),
                                faults_received=dict(X=fx, Y=fy), points=records))
            mpc_rows.append((name, solve_stat_rows([e for r in records for log in r.get("solve_logs", {}).values() for e in log])))
            print(f"{name}: {stats['wins']}-{stats['losses']}, {stats['draws']} draws, "
                  f"{stats['errors']} errors, {stats['truncated']} time-limit/unknown outcomes", flush=True)
    valid = all(r["eligible_for_selection"] for r in results)
    policy_matches = [r for r in results if r["name"].startswith("PPO")]
    selection_score = float(np.mean([r["score"] for r in policy_matches])) if valid and policy_matches else None
    report = dict(policy=str(args.policy.resolve()), config=str(args.config.resolve()),
                  controller_signature=controller_signature(cfg), seed_start=args.seed_start,
                  points_per_match=n, hit_cap=cap, matches=results,
                  eligible_for_selection=valid, selection_score=selection_score,
                  wall_s=time.perf_counter() - t0)
    write_json(args.output_dir / f"selfplay_ppo_{args.tag}_eval.json", report)
    md = [f"# Full MuJoCo self-play evaluation: {args.tag}", "",
          f"Config: {args.config.resolve()}. Policy: {args.policy}. {n} requested points per match; "
          f"seeds start at {args.seed_start}; sides alternate; cap {cap} hits.", "",
          "Execution errors and time limits are separate from game draws. Score is (wins + half draws) / requested points. "
          "Any error or unknown outcome makes a checkpoint ineligible for selection. These are full simulator results.", "",
          "| Match | Wins | Losses | Draws | Errors | Truncated | Score | Mean hits |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results:
        score = "n/a" if r["score"] is None else f"{r['score']:.3f}"
        hits = "n/a" if r["mean_hits"] is None else f"{r['mean_hits']:.1f}"
        md.append(f"| {r['name']} | {r['wins']} | {r['losses']} | {r['draws']} | {r['errors']} | "
                  f"{r['truncated']} | {score} | {hits} |")
    md += ["", "MPC diagnostics:", ""] + [f"- {name}: " + "; ".join(f"{k}: {v}" for k, v in rows)
                                                 for name, rows in mpc_rows]
    text = "\n".join(md) + "\n"
    (args.output_dir / f"selfplay_ppo_{args.tag}_summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
