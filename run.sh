#!/usr/bin/env bash
# Launcher for the final L1 + CHW codec.
#
#   ./run.sh              # setup (if needed) + final evaluation (default)
#   ./run.sh all          # same
#   ./run.sh eval         # final evaluation only
#   ./run.sh baseline     # original baseline codec demo
#   ./run.sh setup        # install inference requirements
#   ./run.sh train        # setup training deps + run L1 training/export/import
#   ./run.sh train-setup  # only check/install training requirements
#   ./run.sh check        # check dependencies
#
# Presentation is not rendered by these scripts; use the committed PDF.

set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-all}"

usage() { sed -n '3,12p' "$0" | sed 's/^# \{0,1\}//'; }

python_version() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null; }
version_ok() { "$1" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 12) else 1)' >/dev/null 2>&1; }

find_python() {
  if [ -x ".venv/bin/python" ] && version_ok ".venv/bin/python"; then echo ".venv/bin/python"
  elif command -v python3.11 >/dev/null 2>&1; then echo "python3.11"
  elif command -v python3 >/dev/null 2>&1; then echo "python3"
  else echo ""; fi
}

uv_python311() {
  echo "Python 3.10/3.11 not found; downloading Python 3.11 with uv ..." >&2
  uv python install 3.11 >&2
  uv python find --managed-python 3.11
}

deps_ok() { "$1" -c "import tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >/dev/null 2>&1; }
deps_train_ok() { "$1" -c "import torch, tensorflow, numpy, PIL, skimage, numba, matplotlib, h5py" >/dev/null 2>&1; }

ensure_venv() {
  if [ -x ".venv/bin/python" ] && ! version_ok ".venv/bin/python" && version_ok "$1"; then
    echo "Existing .venv uses Python $(python_version '.venv/bin/python'); recreating with Python >= 3.11 ..." >&2
    rm -rf .venv
  fi
  if [ ! -x ".venv/bin/python" ]; then
    echo "Creating Python virtual environment in .venv ..." >&2
    "$1" -m venv .venv
  fi
  PY=".venv/bin/python"
}

ensure_pip() {
  if ! "$1" -m pip --version >/dev/null 2>&1; then
    echo "Installing pip into .venv ..." >&2
    "$1" -m ensurepip --upgrade >&2
  fi
}

install_deps() {
  ensure_venv "$1"
  ensure_pip "$PY"
  echo "Installing inference requirements ..." >&2
  "$PY" -m pip install --upgrade pip >&2
  "$PY" -m pip install -r requirements.txt >&2
}


if [ "$MODE" = "-h" ] || [ "$MODE" = "--help" ] || [ "$MODE" = "help" ]; then usage; exit 0; fi

PY="$(find_python)"
[ -n "$PY" ] || { echo "Python 3 not found" >&2; exit 1; }

# If only Python 3.10 (or older) is available, try uv-managed Python 3.11.
# Do not mutate the environment in check mode.
if [ "$MODE" != "check" ] && ! version_ok "$PY"; then
  if command -v uv >/dev/null 2>&1; then
    if ! PY311="$(uv_python311)"; then
      echo "Warning: uv could not provide Python 3.11; continuing with Python $(python_version "$PY")." >&2
    else
      PY="$PY311"
    fi
  else
    echo "Warning: uv not found; continuing with Python $(python_version "$PY")." >&2
    echo "Training may fail if PyTorch has no wheel for this Python version." >&2
  fi
fi

if [ "$MODE" = "setup" ]; then
  install_deps "$PY"
  echo "Inference setup complete."
  exit 0
fi

if [ "$MODE" = "train-setup" ] || [ "$MODE" = "train" ]; then
  ensure_venv "$PY"
  ensure_pip "$PY"
  "$PY" experiments/install_torch.py || \
    echo "Warning: automatic PyTorch install failed; trying requirements-train.txt." >&2
  if ! deps_train_ok "$PY"; then
    "$PY" -m pip install -r requirements-train.txt
  fi
  echo "Training environment: $PY"
  "$PY" -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
  if [ "$MODE" = "train-setup" ]; then
    echo "Training requirements are installed."
    exit 0
  fi
  echo "Running training pipeline ..."
  "$PY" experiments/convert_keras_weights.py
  [ -f models/torch_weights_b1.npz ] || { echo "Conversion failed: models/torch_weights_b1.npz is missing." >&2; exit 1; }
  for b in 1 2 3 4; do
    echo "--- L1 fine-tuning b=$b ---"
    "$PY" experiments/finetune_l1.py --b "$b" --epochs 40
    [ -f "models/l1_b$b.pt" ] || { echo "Training failed: models/l1_b$b.pt is missing." >&2; exit 1; }
  done
  echo "--- export to Keras ---"
  "$PY" experiments/export_final_weights.py
  [ -f models/final_export_b1.npz ] || { echo "Export failed: models/final_export_b1.npz is missing." >&2; exit 1; }
  "$PY" experiments/import_final_keras.py
  [ -f models/encoder_l1_1_1.h5 ] || { echo "Keras import failed: models/encoder_l1_1_1.h5 is missing." >&2; exit 1; }
  echo "Training finished. Run ./run.sh eval to regenerate results."
  exit 0
fi

if [ "$MODE" = "check" ]; then
  echo "Python: $PY"; "$PY" --version
  if ! version_ok "$PY"; then
    if command -v uv >/dev/null 2>&1; then
      echo "Python 3.10/3.11 is not active. Run ./run.sh setup to install 3.11 with uv."
    else
      echo "Python 3.10/3.11 is not active and uv is not installed; setup will fall back to Python $(python_version "$PY")."
    fi
  fi
  if deps_ok "$PY"; then echo "Inference dependencies: OK"; else echo "Inference dependencies: MISSING (run ./run.sh setup)"; fi
  if deps_train_ok "$PY"; then echo "Training dependencies: OK"; else echo "Training dependencies: MISSING (run ./run.sh train)"; fi
  exit 0
fi

# all/eval/baseline: make sure inference dependencies exist, then run.
if ! deps_ok "$PY"; then
  echo "Dependencies are missing."
  install_deps "$PY"
fi

case "$MODE" in
  all|eval|codec|final) "$PY" evaluate_final.py ;;
  baseline)             "$PY" CNNImageCodec.py ;;
  *) echo "Unknown mode: $MODE" >&2; usage; exit 1 ;;
esac
