#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${2:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$1";w=$(CDPATH= cd "$1"&&pwd)
for s in frame bound;do python "$h/$s.py" "$w" "${3:-$base/s13.csv}";done
python "$h/independent.py" "$w"
