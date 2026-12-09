"""One-click course demonstration (double-click run_demo.bat on Windows, run_demo.sh on macOS/Linux; both call this).

    python run_demo.py                  # all three demos in a row; MP4s in results/demo/, opened when finished
    python run_demo.py juggle           # one demo: juggle | rally | learned
    python run_demo.py rally --viewer   # interactive MuJoCo viewer instead of a video (on macOS run with mjpython)

The demos use short budgets (config/demo_*.yaml, a few points) so they finish in minutes on a laptop CPU.
The full experiments and their commands are listed in README.md.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "demo"


@dataclass(frozen=True)
class Demo:
    """One demo: title, script in scripts/, its options, and the Python packages it needs."""
    title: str
    script: str          # in scripts/
    args: tuple          # script options (paths relative to ROOT)
    modules: tuple       # Python packages the demo imports


CORE = ("numpy", "scipy", "yaml", "mujoco", "openarm_mujoco", "matplotlib", "imageio")
DEMOS = {
    "juggle": Demo("Paddle juggling: noisy ball sensing + EKF, heuristic hitting law, computed-torque arm",
                   "juggle.py", ("--config", "config/demo_juggle.yaml", "--tag", "demo", "--video-duration", "15"),
                   CORE),
    "rally": Demo("Two robots, flat-drive rally: MPC swings, sideways rails (cooperative controller)",
                  "two_robot_rally.py", ("--config", "config/demo_rally.yaml", "--tag", "demo_rally",
                                         "--skip-stats", "--video-hits", "12"), CORE + ("casadi",)),
    "learned": Demo("Learned self-play agent (PPO) vs the hand-designed controller, flat drives",
                    "play_learned.py", ("--points", "2"), CORE + ("casadi", "torch")),
}


def missing_modules(names) -> list[str]:
    """The names in `names` that cannot be imported in this environment."""
    return [name for name in names if find_spec(name) is None]


def open_file(path: Path) -> None:
    """Show a finished video with the system's default player (skipped where there is no desktop)."""
    if sys.platform == "win32":
        os.startfile(path)                                   # noqa: S606 (local file we just wrote)
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    elif shutil.which("xdg-open") and os.environ.get("DISPLAY"):
        subprocess.run(["xdg-open", str(path)], check=False)


def run(name: str, extra: list[str], open_video: bool) -> int:
    """Run one demo in its own process (video to results/demo/<name>.mp4 unless --viewer); report its time and open
    the video. Returns the script's exit code (2 = missing packages).
    """
    demo = DEMOS[name]
    missing = missing_modules(demo.modules)
    if missing:
        print("Missing packages for this demo: " + ", ".join(missing), file=sys.stderr)
        print(f'Install with: "{sys.executable}" -m pip install -r "{ROOT / "requirements-demo.txt"}"', file=sys.stderr)
        return 2
    video = None if "--viewer" in extra else OUT / f"{name}.mp4"
    cmd = [sys.executable, str(ROOT / "scripts" / demo.script), *demo.args, *extra]
    if video:
        cmd += ["--video", str(video)]
    env = os.environ.copy()
    if sys.platform.startswith("linux") and "DISPLAY" not in env:
        env.setdefault("MUJOCO_GL", "egl")           # headless Linux: offscreen rendering (Windows/macOS: MuJoCo default)
    print(f"\n=== {name}: {demo.title}", flush=True)
    t0 = time.time()
    code = subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode   # own process: safe for worker pools
    print(f"=== {name}: {'done' if code == 0 else f'FAILED (exit {code})'} in {time.time() - t0:.0f} s"
          + (f" -> {video}" if video and code == 0 else ""), flush=True)
    if code == 0 and video and open_video:
        open_file(video)
    return code


def main(argv=None) -> int:
    """Usage: run_demo.py [juggle|rally|learned|all] [--no-open] [options passed to the demo script(s)]."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    name = argv.pop(0) if argv and not argv[0].startswith("-") else "all"     # the demo name can only come first
    if name not in (*DEMOS, "all"):
        print(f"unknown demo '{name}'; choose from: {', '.join(DEMOS)}, all", file=sys.stderr)
        return 2
    open_video = "--no-open" not in argv
    extra = [a for a in argv if a != "--no-open"]                           # everything else goes to the script(s)
    OUT.mkdir(parents=True, exist_ok=True)
    names = list(DEMOS) if name == "all" else [name]
    return max(run(n, extra, open_video) for n in names)


if __name__ == "__main__":
    raise SystemExit(main())
