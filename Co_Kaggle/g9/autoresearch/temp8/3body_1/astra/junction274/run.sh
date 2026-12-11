#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HIGHS_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${2:-$base/local_replay}:$base/seam:$par:$par/compact"
c++ -O3 -fPIC -shared "$h/sat.cpp" -o "$h/strict.so"
c++ -O3 -fPIC -shared "$h/polygon.cpp" -o "$h/polygon.so"
python "$h/prepare.py" "${1:-$base/s6.csv}" "$h"
python "$h/fit.py" 0 > "$h/arm0.log" & pid=$!;python "$h/fit.py" 1 > "$h/arm1.log";wait "$pid"
