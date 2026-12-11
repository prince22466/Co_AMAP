#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$h");base=$(dirname "$par");out=$3
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${4:-$base/local_replay}:$base/seam:$par:$par/compact:$par/recover29"
mkdir -p "$out";g++ -O3 -std=c++17 -shared -fPIC "$par/recover29/overlap.cpp" -o "$par/recover29/kernel.so";g++ -O3 -std=c++17 -shared -fPIC "$h/edges.cpp" -o "$h/edges.so"
python "$h/diagnose.py" "$1" "$2" "$out/graph.json";python "$h/fit.py" "$2" "$out" prepare
python "$h/fit.py" "$2" "$out" 0 >"$out/targeted.log" & a=$!
python "$h/fit.py" "$2" "$out" 1 >"$out/control.log" & b=$!
wait "$a";wait "$b"
python "$h/contract.py" "$out" 0 >"$out/contract_0.log" & a=$!
python "$h/contract.py" "$out" 1 >"$out/contract_1.log" & b=$!
wait "$a";wait "$b"
python "$h/check.py" "$1" "$2" "$out"
