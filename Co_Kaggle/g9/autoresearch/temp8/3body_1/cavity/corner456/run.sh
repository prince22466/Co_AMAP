#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2";python "$h/go.py" "$1" "$2" prep
python "$h/go.py" "$1" "$2" 0 > "$2"/arm0.log & aa=$!;python "$h/go.py" "$1" "$2" 1 > "$2"/arm1.log & bb=$!;wait "$aa";wait "$bb"
c++ -O3 -shared -fPIC "$h/bevel.cpp" -o "$2"/kernel.so;python "$h/check.py" "$1" "$2" 0 >"$2"/post0.log & aa=$!;python "$h/check.py" "$1" "$2" 1 >"$2"/post1.log & bb=$!; wait "$aa"; wait "$bb";python "$h/check.py" "$1" "$2"
python "$h/anatomy.py" "$1" "$2"
