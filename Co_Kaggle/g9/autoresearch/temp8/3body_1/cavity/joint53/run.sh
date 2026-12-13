#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/refill:$par/capacity:$par/three"
mkdir -p "$2";python "$h/experiment.py" "$1" "$2" fixture;python "$h/experiment.py" "$1" "$2" prepare;python "$h/experiment.py" "$1" "$2" guided & a=$!;python "$h/experiment.py" "$1" "$2" random;wait "$a";c++ -O3 -shared -fPIC "$par/corner456/bevel.cpp" -o "$2/loss.so";python "$h/repair.py" "$1" "$2" guided & b=$!;python "$h/repair.py" "$1" "$2" random;wait "$b";python "$h/check.py" "$1" "$2"
