#!/usr/bin/env bash
# One-click demo for macOS / Linux. Double-click run_demo.command (macOS) or run:  bash run_demo.sh
# First run only: creates .venv-demo and installs requirements-demo.txt (PyTorch CPU included; a few minutes).
# Afterwards it starts the demos at once. Options are passed on, e.g.  bash run_demo.sh rally --viewer
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
VENV=.venv-demo

"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or newer is required")'
if [[ ! -f $VENV/.installed ]]; then                  # marker written only after a complete install
  echo "First run: setting up $VENV (a few minutes)..."
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  if [[ $(uname) == Linux ]]; then                    # the default Linux wheel bundles CUDA (~2 GB); the CPU one is enough
    "$VENV/bin/python" -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
  fi
  "$VENV/bin/python" -m pip install -r requirements-demo.txt
  touch "$VENV/.installed"
fi
exec "$VENV/bin/python" run_demo.py "$@"
