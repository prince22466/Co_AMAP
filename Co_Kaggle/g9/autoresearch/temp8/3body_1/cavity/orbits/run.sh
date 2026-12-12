#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2";python "$h/screen.py" "$1" "${4:-$base/gaps.csv}" "$2"/inventory.json >"$2"/inventory.log
c++ -O3 -shared -fPIC "$par/recover29/overlap.cpp" -o "$2"/kernel.so;python "$h/experiment.py" "$1" "$2" prep
python "$h/experiment.py" "$1" "$2" 0 >"$2"/a0.log & aa=$!;python "$h/experiment.py" "$1" "$2" 1 >"$2"/a1.log & bb=$!;wait "$aa";wait "$bb"
python "$h/check.py" "$1" "$2"
