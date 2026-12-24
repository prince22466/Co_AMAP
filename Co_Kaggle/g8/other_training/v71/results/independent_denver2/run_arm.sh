#!/usr/bin/env bash
# Portable launch wrapper; original executed wrapper digest recorded separately.
# Usage: bash run_arm.sh ARM HISTORICAL_REPO EXACT_NOTEBOOK NEW_OUT_DIR
set -euo pipefail
arm="$1"; repo="$(realpath "$2")"; nb="$(realpath "$3")"; dest="$(realpath -m "$4")"
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
case "$arm" in v68) v=68;; e119|cc602) v=71;; *) exit 2;; esac
exec "${PYTHON:-python}" "$here/run.py" --repo "$repo" --case building_train_4/denver_2 --phase independent --version "$v" --notebook "$nb" --steps 8640 --arm "$arm" --lock "$here/lock.json" --out "$dest"
