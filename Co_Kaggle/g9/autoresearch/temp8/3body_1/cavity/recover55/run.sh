#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par");out=$2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/recover29"
mkdir -p "$out";g++ -O3 -std=c++17 -shared -fPIC "$par/recover29/overlap.cpp" -o "$par/recover29/kernel.so";g++ -O3 -std=c++17 -shared -fPIC "$par/exchange29/edges.cpp" -o "$h/edges55.so"
python "$h/seeds55.py" "$1" "$out"
python "$h/search55.py" "$out" 0 >"$out/direct.log" & a=$!
python "$h/search55.py" "$out" 1 >"$out/exchange.log" & b=$!
wait "$a";wait "$b"
python "$h/check55.py" "$1" "$out"
