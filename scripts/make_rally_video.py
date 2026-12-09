"""Long two-robot flat-drive rally video (1-2 min): one continuous rally cut between camera angles, a live shot
counter, a slow-motion replay, and title / end cards with statistics from the same run.

Why the cuts are continuous: the simulation is deterministic for a seed, so rendering that seed once per camera gives
the same rally in every clip (checked: identical hit times). The edit switches clips at the same simulation time.

Steps (each reusable on its own):
    --check SEEDS   simulate candidate seeds without rendering, print how many shots each rally reaches
    (default)       render the chosen seed from every camera (+ a slow-motion replay of its first shots), then compose
    --skip-render   compose again from existing clips (e.g. after changing captions or cut timing)

    python scripts/make_rally_video.py --check 3 5 7 --hits 140
    python scripts/make_rally_video.py --seed 5 --hits 140
Output: results/rally_long.mp4 (clips and per-clip hit times in results/rally_long_clips/).
"""

from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux") and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")          # headless Linux server; Windows/macOS use MuJoCo's default
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import imageio.v2 as iio  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_showreel import CAMS, FPS, caption, card, fit  # noqa: E402  (shared look with the other showreels)
from tt.config import REPO, RESULTS, load_config  # noqa: E402

CONFIG = REPO / "config" / "rally_flat.yaml"
CLIPS = RESULTS / "rally_long_clips"
OUT = RESULTS / "rally_long.mp4"

# Edit: the main rally cycles through these views, CUT_EVERY seconds each (labels shown in the top bar).
VIEWS = {
    "broadcast": ("Broadcast view", None),            # None = the config's own oblique camera (config/rally2.yaml)
    "behind_a": ("Behind robot A", CAMS["behind_a"]),
    "side": ("Side view", CAMS["side"]),
    "top": ("Top view", CAMS["top"]),
}
CUT_EVERY = 20.0          # s of rally per camera before cutting to the next view
REPLAY = dict(view="close_b", hits=6, slowmo=3.0)   # slow-motion replay of the rally's first shots
TITLE_S, END_S = 4.0, 6.0


def flat_config(cam: dict | None) -> dict:
    """The flat-rally config with the render camera replaced by `cam` (None = keep the config's)."""
    cfg = copy.deepcopy(load_config(CONFIG))
    if cam:
        cfg["render"].update(cam)
    return cfg


def simulate(job):
    """Run one rally (optionally rendered). Returns (seed, shots, fault, hit list [(time, player, y)])."""
    seed, hits, cam, video, slowmo = job
    from tt.rally2 import run_rally

    r = run_rally(flat_config(cam), seed, hits, video=video, slowmo=slowmo)
    return seed, len(r.hits), r.fault, [(float(e.t), p, float(e.pos[1])) for p, e in r.hits]


def check(seeds, hits, workers):
    """Simulate candidate seeds without rendering and print how many shots each rally reaches."""
    with ProcessPoolExecutor(workers) as ex:
        for seed, n, fault, _ in ex.map(simulate, [(s, hits, None, None, 1.0) for s in seeds]):
            print(f"seed {seed}: {n} shots, ended by {fault}", flush=True)


def render(seed, hits, workers):
    """Render the seed from every view plus the replay; save each clip's hit list; verify all views agree."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    jobs = {v: (seed, hits, cam, CLIPS / f"{v}.mp4", 1.0) for v, (_, cam) in VIEWS.items()}
    jobs["replay"] = (seed, REPLAY["hits"], CAMS[REPLAY["view"]], CLIPS / "replay.mp4", REPLAY["slowmo"])
    with ProcessPoolExecutor(workers) as ex:
        results = dict(zip(jobs, ex.map(simulate, jobs.values())))
    for name, (_, n, fault, hit_list) in results.items():
        (CLIPS / f"{name}.json").write_text(json.dumps(dict(seed=seed, shots=n, fault=fault, hits=hit_list)))
        print(f"{name}: {n} shots, ended by {fault}", flush=True)
    ref = np.array([h[0] for h in results["broadcast"][3]])
    for name in VIEWS:
        t = np.array([h[0] for h in results[name][3]])
        if t.shape != ref.shape or not np.allclose(t, ref, atol=1e-9):
            sys.exit(f"view {name} simulated a different rally than broadcast: cuts would not be continuous")


def compose():
    """Assemble results/rally_long.mp4 from the rendered clips: title card, main rally cut between views with a shot
    counter, slow-motion replay, statistics card.
    """
    meta = {v: json.loads((CLIPS / f"{v}.json").read_text()) for v in (*VIEWS, "replay")}
    main = meta["broadcast"]
    hit_t = np.array([h[0] for h in main["hits"]])
    ys = np.array([h[2] for h in main["hits"]])
    rally_end = hit_t[-1] + 1.0 if len(hit_t) else 0.0
    order = list(VIEWS)
    wr = iio.get_writer(OUT, fps=FPS, macro_block_size=8, quality=8)
    for f in card("Two OpenArm robots: a flat-drive rally",
                  ["Full MuJoCo physics, MPC swings on sideways rails",
                   f"One continuous rally of {main['shots']} shots, seed {main['seed']} (real time)"], TITLE_S):
        wr.append_data(f)

    # Main rally: read all view clips in lockstep (same simulation time), keep the frame of the active view.
    readers = {v: iio.get_reader(CLIPS / f"{v}.mp4") for v in order}
    step = round(readers[order[0]].get_meta_data()["fps"] / FPS)      # 60 fps source -> 30 fps output
    src_fps = FPS * step
    for i, frames in enumerate(zip(*readers.values())):
        t = i / src_fps
        if t > rally_end:
            break
        if i % step:
            continue
        view = order[int(t // CUT_EVERY) % len(order)]
        shot = int(np.searchsorted(hit_t, t, side="right"))
        hitter = "A" if shot % 2 else "B"
        text = f"Shot {shot}" + (f"  ·  robot {hitter} hits" if shot else "  ·  serve") + "  ·  1x real time"
        wr.append_data(caption(fit(frames[order.index(view)]), text, VIEWS[view][0]))
    for rd in readers.values():
        rd.close()

    # Slow-motion replay of the first shots (same rally, close camera).
    rd = iio.get_reader(CLIPS / "replay.mp4")
    step = round(rd.get_meta_data()["fps"] / FPS)
    replay_end = (meta["replay"]["hits"][-1][0] + 0.5) * REPLAY["slowmo"]
    for i, fr in enumerate(rd):
        if i / rd.get_meta_data()["fps"] > replay_end:
            break
        if i % step == 0:
            wr.append_data(caption(fit(fr), f"Replay: shots 1-{REPLAY['hits']}  ·  {REPLAY['slowmo']:g}x slow motion",
                                   "Close-up, robot B side"))
    rd.close()

    span = f"{ys.min():+.2f} to {ys.max():+.2f} m" if len(ys) else "-"
    for f in card("Rally statistics", [f"{main['shots']} shots in {rally_end:.0f} s, ended by: {main['fault']}",
                                       f"Hit positions across the table: y = {span}",
                                       "Same seed in every view: one rally, several cameras"], END_S):
        wr.append_data(f)
    wr.close()
    print(f"wrote {OUT}", flush=True)


def main() -> None:
    """CLI: --check seeds, or render the chosen seed from every camera and compose the video."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=int, nargs="+", metavar="SEED", help="simulate these seeds without rendering")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hits", type=int, default=140, help="shot cap of the rally (~0.72 s per shot)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(args.check, args.hits, args.workers)
        return
    if not args.skip_render:
        render(args.seed, args.hits, args.workers)
    compose()


if __name__ == "__main__":
    main()
