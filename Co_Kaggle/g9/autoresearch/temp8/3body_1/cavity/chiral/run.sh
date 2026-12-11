#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/orbits:$par/prior530"
mkdir -p "$2";python "$h/capture.py" "$1" "$2";c++ -O3 -shared -fPIC "$par/corner456/bevel.cpp" -o "$2/kernel.so"
python "$h/work.py" "$2" 1 & a=$!;python "$h/work.py" "$2" 0;wait "$a"
python "$h/work.py" "$2" 1 polish & a=$!;python "$h/work.py" "$2" 0 polish;wait "$a"
python "$h/check.py" "$1" "$2"
