#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
src=${1:-../../../s13.csv}
if [ "${2:-}" = rebuild ]; then
 g++ -std=c++17 -O3 -shared -fPIC fast.cpp -o fast.so
 g++ -std=c++17 -O3 -shared -fPIC slide.cpp -o intervals.so
 python control.py >&2
 python work.py "$src" >&2
 python warp.py "$src" >&2
fi
PYTHONPATH="${PYTHONPATH:-}:../../../local_replay" python replay.py "$src"
