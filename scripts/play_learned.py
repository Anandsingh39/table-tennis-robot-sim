"""Evaluate the trained self-play policy in the full simulator, without retraining; optionally film the points.

The learned agent plays flat-drive points against the hand-designed cooperative controller (sides alternate), or
against itself (--opponent learned: the policy chooses the shots of both robots). Both robots have the same physics,
MPC swings and rails; only the SHOT CHOICE differs. A point ends when a robot faults (net, out, double bounce,
miss) or after the hit cap (draw).

    python scripts/play_learned.py                         # 6 points, score table only (about 5-10 min on a laptop CPU)
    python scripts/play_learned.py --points 10 --video results/learned_vs_cooperative.mp4
    python scripts/play_learned.py --opponent learned --points 16 --video results/learned_vs_learned.mp4 --max-seconds 90

Policy: trained/flat_selfplay_policy.pt (PPO, 3 rounds of model-based self-play; see README "Reinforcement learning").
"""

from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux") and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")          # headless Linux server; Windows/macOS use MuJoCo's default
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import tempfile  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tt.config import REPO, load_config  # noqa: E402

CONFIG = REPO / "config" / "selfplay_flat.yaml"
POLICY = REPO / "trained" / "flat_selfplay_policy.pt"
SEED0 = 9_500_000          # serve seeds outside every training / evaluation block used during development
HIT_CAP = 30               # as the training game and the final evaluation (selfplay.max_hits)


def play(job):
    """One point. Returns (index, learned side, winner, fault, hits, clip path or None)."""
    i, policy, clip, opponent = job
    from tt.rally2 import run_rally
    from tt.strategy import make_policy

    cfg = load_config(CONFIG)
    learned_side = "A" if i % 2 == 0 else "B"           # alternate sides: the serve always goes to A
    learned = make_policy("ppo", cfg, str(policy), seed=SEED0 + i)
    other = (make_policy("ppo", cfg, str(policy), seed=SEED0 + 1000 + i) if opponent == "learned"
             else make_policy("cooperative", cfg, None, seed=SEED0 + i))
    strategies = {"A": learned, "B": other} if learned_side == "A" else {"A": other, "B": learned}
    r = run_rally(cfg, SEED0 + i, HIT_CAP, video=clip, strategies=strategies)
    winner = None if r.fault_by not in ("A", "B") else ("B" if r.fault_by == "A" else "A")
    return i, learned_side, winner, r.fault, len(r.hits), clip


def film(results, out: Path, opponent: str, max_seconds: float | None) -> None:
    """Join the per-point clips with captions (who won and how); whole points only, up to max_seconds."""
    import imageio.v2 as iio
    from make_showreel import FPS, caption, card, fit

    wr = iio.get_writer(out, fps=FPS, macro_block_size=8, quality=8)
    selfplay = opponent == "learned"
    title = "Learned agent vs learned agent" if selfplay else "Learned agent vs hand-designed controller"
    sub = ("The same PPO self-play policy chooses the shots of BOTH robots" if selfplay
           else "PPO policy from model-based self-play; sides alternate every point")
    title_s = 4.0
    for f in card(title, [sub, "Flat drives, MPC swings, rails · real time, full MuJoCo physics"], title_s):
        wr.append_data(f)
    total = title_s
    for n, (i, side, winner, fault, hits, clip) in enumerate(results, 1):
        rd = iio.get_reader(clip)
        meta = rd.get_meta_data()
        if max_seconds and n > 1 and total + meta["duration"] > max_seconds:
            rd.close()
            break
        if winner is None:
            result = "draw (hit cap)"
        elif selfplay:
            result = f"robot {winner} wins ({fault} by robot {'B' if winner == 'A' else 'A'})"
        else:
            result = ("learned agent wins" if winner == side else "cooperative wins") + f" ({fault})"
        who = "both robots learned" if selfplay else f"learned = robot {side}"
        text = f"Point {n}: {who}  ·  {hits} hits  ·  {result}"
        step = round(meta["fps"] / FPS)
        for k, frame in enumerate(rd):
            if k % step == 0:
                wr.append_data(caption(fit(frame), text, "Broadcast view"))
        rd.close()
        total += meta["duration"]
    wr.close()
    print(f"wrote {out}")


def main() -> None:
    """CLI: play --points points with the trained policy against the cooperative controller or itself, print a score
    table, optionally render the captioned video.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--policy", type=Path, default=POLICY)
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--opponent", choices=("cooperative", "learned"), default="cooperative",
                    help="the other robot's shot choice: hand-designed controller, or the learned policy as well")
    ap.add_argument("--video", type=Path, help="also render the points into one captioned MP4")
    ap.add_argument("--max-seconds", type=float, help="video length budget (whole points only)")
    args = ap.parse_args()
    if not args.policy.exists():
        ap.error(f"trained policy not found: {args.policy}")
    with tempfile.TemporaryDirectory(prefix="tt_points_") as tmp:          # per-point clips, deleted afterwards
        clips = [Path(tmp) / f"point_{i:02d}.mp4" if args.video else None for i in range(args.points)]
        with ProcessPoolExecutor(min(args.workers, args.points)) as ex:
            results = sorted(ex.map(play, [(i, args.policy, clips[i], args.opponent) for i in range(args.points)]))
        print(f"{'point':>5} {'learned':>8} {'winner':>8} {'hits':>5}  how it ended")
        for i, side, winner, fault, hits, _ in results:
            who = "draw" if winner is None else ("learned" if winner == side else "other")
            print(f"{i + 1:>5} {side:>8} {who:>8} {hits:>5}  {fault}")
        if args.opponent == "learned":
            a = sum(w == "A" for _, _, w, *_ in results)
            b = sum(w == "B" for _, _, w, *_ in results)
            print(f"learned vs learned: robot A {a}, robot B {b}, draws {len(results) - a - b}")
        else:
            wins = sum(w == s for _, s, w, *_ in results)
            losses = sum(w is not None and w != s for _, s, w, *_ in results)
            print(f"learned agent vs cooperative: {wins} wins, {losses} losses, {len(results) - wins - losses} draws")
        if args.video:
            args.video.parent.mkdir(parents=True, exist_ok=True)
            film(results, args.video, args.opponent, args.max_seconds)


if __name__ == "__main__":
    main()
