#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2"; c++ -O3 -fPIC -shared "$h/moves.cpp" -o "$2"/moves.so
python "$h/go.py" "$1" "$2"
python "$h/diskcover.py" "$2"
python "$h/compare.py" "$2"
