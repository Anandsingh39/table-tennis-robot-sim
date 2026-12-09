"""Self-play v2, step 1: record real stroke-level transitions from full rally points (MuJoCo + MPC, CPU).

Each point: robots A and B each get an exploration policy (tt.strategy.ExplorePolicy; kind drawn from collect.mix:
uniform random shots, the cooperative shot + noise, or the CEM strategy + noise; random rail recovery targets).
Transitions (tt.selfplay_data) are saved in shards of collect.shard_points points under
results/selfplay_gpu/<tag>/shard_XXXX.npz; existing shards are skipped, so an interrupted run resumes.
A `--policy PATH` adds a trained PPO policy (with exploration) to the mix (later data rounds).

Usage:
    nohup python scripts/collect_transitions.py --points 4000 --tag round1 > results/selfplay_gpu/collect_round1.log 2>&1 &
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt.config import REPO, RESULTS, load_config  # noqa: E402
from tt.evaluation import write_json  # noqa: E402
from tt.selfplay_protocol import controller_signature  # noqa: E402
from tt.strategy import observation_size  # noqa: E402

CFG = REPO / "config" / "selfplay_ppo.yaml"
OUT = RESULTS / "selfplay_gpu"


def point(args):
    """Worker: play one full-simulator point with two exploration policies drawn from collect.mix (plus the PPO
    policy if given). args = (config or path, seed, hit cap, policy path). Returns (seed, policy names,
    transitions, fault or 'error: ...', wall time [s]).
    """
    cfg_path, seed, max_hits, policy_path = args
    from tt.selfplay_data import point_transitions
    from tt.strategy import make_policy, play_point

    cfg = cfg_path if isinstance(cfg_path, dict) else load_config(cfg_path)
    rng = np.random.default_rng(seed)
    mix = dict(cfg["collect"]["mix"])
    if policy_path:
        mix["explore_ppo"] = mix.get("explore_ppo", 0.4)
    kinds, probs = list(mix), np.array(list(mix.values()), float)
    theta = np.load(RESULTS / "rl" / "theta.npy")
    pols, names = [], []
    for k in range(2):
        kind = kinds[rng.choice(len(kinds), p=probs / probs.sum())]
        if kind == "explore_ppo":
            from tt.ppo_policy import load_policy
            pol = load_policy(policy_path, cfg, explore=True, seed=seed * 2 + k)
        else:
            pol = make_policy(kind, cfg, theta if kind == "explore_cem" else None, seed=seed * 2 + k)
        pols.append(pol)
        names.append(kind)
    t0 = time.time()
    try:
        res = play_point(cfg, seed, pols[0], pols[1], max_hits)
    except Exception as exc:          # a failed serve solve etc.: no transitions from this point
        return seed, names, [], f"error: {exc}", time.time() - t0
    return seed, names, point_transitions(res), res["fault"], time.time() - t0


def main() -> None:
    """CLI: collect --points full-simulator points in shards of collect.shard_points under
    results/selfplay_gpu/<tag>/ (resumable; refuses shards of another controller).
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CFG)
    ap.add_argument("--points", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--policy", type=Path, default=None, help="trained PPO policy to add to the exploration mix")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    from tt.selfplay_data import stack

    cfg = load_config(args.config)
    if args.points <= 0:
        ap.error("--points must be positive")
    cc = cfg["collect"]
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    signature = controller_signature(cfg)
    size = observation_size(cfg)
    manifest = out / "collection_config.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous.get("controller_signature") != signature:
            ap.error("this collection tag belongs to another controller; use a new --tag")
    elif any(out.glob("shard_*.npz")):
        ap.error("existing shards have no controller manifest; use a new collection --tag")
    write_json(manifest, dict(controller_signature=signature, observation_size=size,
                              config=cfg, policy=str(args.policy) if args.policy else None))
    n_shards = -(-args.points // cc["shard_points"])
    seed0 = cc["seed0"] + 1_000_000 * (zlib.crc32(args.tag.encode()) % 1000)     # a separate seed block per tag
    with ProcessPoolExecutor(args.workers or cc["workers"]) as ex:
        for s in range(n_shards):
            path = out / f"shard_{s:04d}.npz"
            count = min(cc["shard_points"], args.points - s * cc["shard_points"])
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    if ("controller_signature" not in old or "point_count" not in old or
                            str(old["controller_signature"].item()) != signature or
                            int(old["point_count"].item()) != count or old["obs"].shape[1] != size):
                        ap.error(f"incompatible existing shard {path}; use a new collection --tag")
                continue
            t0 = time.time()
            seeds = [seed0 + s * cc["shard_points"] + j for j in range(count)]
            jobs = [(cfg, sd, cc["max_hits"], str(args.policy) if args.policy else "") for sd in seeds]
            trans, seed_of, kinds_of, faults = [], [], [], []
            for seed, names, tr, fault, wall in ex.map(point, jobs):
                trans += tr
                seed_of += [seed] * len(tr)
                kinds_of += ["|".join(names)] * len(tr)
                faults.append(fault)
            np.savez_compressed(path, **stack(trans, obs_size=size, seed=seed_of, kinds=kinds_of,
                                             controller_signature=signature, point_count=count))
            n_err = sum(str(f).startswith("error") for f in faults)
            print(f"shard {s + 1}/{n_shards}: {len(trans)} transitions from {len(seeds)} points "
                  f"({n_err} errors) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
