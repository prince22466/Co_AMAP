#!/usr/bin/env bash
# Usage: bash run_pair.sh REPO BASELINE_NOTEBOOK CANDIDATE_NOTEBOOK OUT_DIR
set -euo pipefail
repo="$(realpath "$1")"
base="$(realpath "$2")"
candidate="$(realpath "$3")"
dest="$(realpath -m "$4")"
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
mkdir -p "$dest"
python "$here/run.py" --repo "$repo" --case building_train_5/denver_3 --phase dev --steps 1160 --version 68 --notebook "$base" --out "$dest/denver5_1160_v68"
python "$here/run.py" --repo "$repo" --case building_train_5/denver_3 --phase dev --steps 1160 --version 71 --notebook "$candidate" --out "$dest/denver5_1160_cc602_v71"
