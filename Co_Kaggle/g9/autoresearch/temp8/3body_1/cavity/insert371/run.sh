#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2";g++ -O3 -std=c++17 -fPIC -shared "$h/motion.cpp" -o "$h/motion.so"
python "$h/pre.py" "$1" "$2"
python "$h/attempt.py" "$1" "$2" 0 >"$2/ind.log" & a=$!
python "$h/attempt.py" "$1" "$2" 1 >"$2/joint.log" & b=$!
wait "$a";wait "$b";python "$h/check.py" "$1" "$2"
