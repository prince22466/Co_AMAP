#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$here");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/recover29${PYTHONPATH:+:$PYTHONPATH}"
g++ -O3 -std=c++17 -shared -fPIC "$par/recover29/overlap.cpp" -o "$par/recover29/kernel.so"
g++ -O3 -std=c++17 -shared -fPIC "$here/patch.cpp" -o "$here/patch.so"
python "$here/experiment.py" "$1" "$2" prepare
python "$here/experiment.py" "$1" "$2" 0 >"$2/mod.log" & a=$!
python "$here/experiment.py" "$1" "$2" 1 >"$2/high.log" & b=$!
wait "$a";wait "$b"
python "$here/hinge.py" "$2" register
python "$here/hinge.py" "$2" 0 >"$2/hmod.log" & a=$!
python "$here/hinge.py" "$2" 1 >"$2/hhigh.log" & b=$!
wait "$a";wait "$b"
python "$here/check.py" "$1" "$2"
