#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
g++ -O3 -std=c++17 -mpopcnt -fPIC -shared "$h/cut.cpp" -o "$h/cut.so"
mkdir -p "$2";g++ -O3 -std=c++17 -Wno-return-type "$base/slabs/window.cpp" -o "$2/win"
python "$h/go.py" "$1" "$2";python "$h/check.py" "$1" "$2";python "$h/compare.py" "$1" "$2" "$2/win"
