"""Single entry point for the course demonstration; existing script arguments remain available."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
DEMOS = {"juggle": "juggle.py", "rally": "two_robot_rally.py"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, epilog="Examples: python run_demo.py juggle --true-state; "
                                 "python run_demo.py rally; append script options such as --video PATH or --config PATH.")
    ap.add_argument("demo", choices=DEMOS, help="short seeded juggling or two-robot MPC demonstration")
    if not argv or argv[0] in ("-h", "--help"):
        ap.print_help()
        return 0
    choice = ap.parse_args(argv[:1]).demo
    modules = ["numpy", "scipy", "yaml", "mujoco", "openarm_mujoco", "matplotlib"]
    if choice == "rally":
        modules.append("casadi")
    if "--video" in argv:
        modules.append("imageio")
    missing = [name for name in modules if find_spec(name) is None]
    if missing:
        print("Missing demo dependencies: " + ", ".join(missing), file=sys.stderr)
        print(f'Install with: "{sys.executable}" -m pip install -r "{ROOT / "requirements-core.txt"}"', file=sys.stderr)
        return 2
    script = ROOT / "scripts" / DEMOS[choice]
    config = ROOT / "config" / f"demo_{choice}.yaml"
    # The original scripts resolve model/config assets from REPO, not the current directory.
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    old_argv = sys.argv
    sys.argv = [str(script), "--config", str(config), "--tag", f"demo_{choice}", *argv[1:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = old_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
