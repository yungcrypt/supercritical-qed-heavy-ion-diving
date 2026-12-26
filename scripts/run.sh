#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$HOME/.cache/boltzmann_venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="python3"
fi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

MODE="${1:---test}"

case "$MODE" in
  --test)
    echo "[Paper V] Running automated verification test suite..."
    "$PY" -m unittest discover -s "$ROOT_DIR/tests" -p "test_*.py" -v
    ;;
  --figures)
    echo "[Paper V] Regenerating vector PDF figures..."
    "$PY" "$ROOT_DIR/scripts/generate_paper5_figures.py"
    ;;
  --paper)
    echo "[Paper V] Compiling LaTeX manuscript via offline Tectonic..."
    cd "$ROOT_DIR/paper"
    "$HOME/.cache/tectonic/bin/tectonic" -X compile --only-cached main.tex
    mv -f main.pdf Paper5_Supercritical_QED_Diving.pdf
    echo "[Paper V] Built: $ROOT_DIR/paper/Paper5_Supercritical_QED_Diving.pdf"
    ;;
  --all)
    echo "[Paper V] Running all 4 supercritical QED & BSM experiments..."
    "$PY" "$ROOT_DIR/experiments/01_two_center_supercritical_diving.py"
    "$PY" "$ROOT_DIR/experiments/02_td_dirac_positron_spectra_sticking.py"
    "$PY" "$ROOT_DIR/experiments/03_uehling_vp_and_convergence.py"
    "$PY" "$ROOT_DIR/experiments/04_new_physics_bsm_probes.py"
    "$PY" "$ROOT_DIR/scripts/generate_paper5_figures.py"
    "$PY" -m unittest discover -s "$ROOT_DIR/tests" -p "test_*.py" -v
    ;;
  *)
    echo "Usage: $0 [--test | --figures | --paper | --all]"
    exit 1
    ;;
esac
