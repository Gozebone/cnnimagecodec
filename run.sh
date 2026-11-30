#!/usr/bin/env bash
# Launcher for the final L1 + CHW codec.
#
#   ./run.sh                 # final evaluation (tables, RD plot, visuals)
#   ./run.sh eval            # same
#   ./run.sh baseline        # original baseline codec demo
#   ./run.sh presentation    # compile the Typst presentation
#   ./run.sh all             # evaluation + presentation
#   ./run.sh setup           # create .venv and install requirements
#   ./run.sh check           # check dependencies
#
# On a fresh clone use ./run.sh setup once (or just ./run.sh, it bootstraps).

set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-eval}"

usage() { sed -n '3,12p' "$0" | sed 's/^# \{0,1\}//'; }

find_python() {
  if [ -x ".venv/bin/python" ]; then echo ".venv/bin/python"
  elif command -v python3.11 >/dev/null 2>&1; then echo "python3.11"
  elif command -v python3 >/dev/null 2>&1; then echo "python3"
  else echo ""; fi
}

deps_ok() { "$1" -c "import tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >/dev/null 2>&1; }

install_deps() {
  local py="$1"
  if [ ! -x ".venv/bin/python" ]; then
    echo "Creating Python virtual environment in .venv ..." >&2
    "$py" -m venv .venv
  fi
  echo "Installing requirements ..." >&2
  .venv/bin/python -m pip install --upgrade pip >&2
  .venv/bin/python -m pip install -r requirements.txt >&2
  PY=".venv/bin/python"
}

if [ "$MODE" = "-h" ] || [ "$MODE" = "--help" ] || [ "$MODE" = "help" ]; then usage; exit 0; fi

if [ "$MODE" = "presentation" ]; then
  command -v typst >/dev/null 2>&1 || { echo "typst not found; open presentation/presentation.pdf" >&2; exit 1; }
  typst compile --root . presentation/presentation.typ presentation/presentation.pdf
  echo "Wrote presentation/presentation.pdf"
  exit 0
fi

PY="$(find_python)"
[ -n "$PY" ] || { echo "Python 3 not found" >&2; exit 1; }

if [ "$MODE" = "setup" ]; then install_deps "$PY"; echo "Setup complete."; exit 0; fi
if [ "$MODE" = "check" ]; then
  echo "Python: $PY"; "$PY" --version
  if deps_ok "$PY"; then echo "Dependencies: OK"; else echo "Dependencies: MISSING (run ./run.sh setup)"; exit 1; fi
  exit 0
fi

if ! deps_ok "$PY"; then echo "Dependencies are missing."; install_deps "$PY"; fi

case "$MODE" in
  eval|codec|final) "$PY" evaluate_final.py ;;
  baseline)         "$PY" CNNImageCodec.py ;;
  all)
    "$PY" evaluate_final.py
    if command -v typst >/dev/null 2>&1; then
      typst compile --root . presentation/presentation.typ presentation/presentation.pdf
      echo "Wrote presentation/presentation.pdf"
    else
      echo "typst not found, presentation not rebuilt." >&2
    fi ;;
  *) echo "Unknown mode: $MODE" >&2; usage; exit 1 ;;
esac
