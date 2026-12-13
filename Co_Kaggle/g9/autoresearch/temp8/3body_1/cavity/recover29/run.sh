#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$here");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact${PYTHONPATH:+:$PYTHONPATH}"
g++ -O3 -std=c++17 -shared -fPIC "$here/overlap.cpp" -o "$here/kernel.so"
python "$here/run29.py" "$1" "$2" prepare
python "$here/run29.py" "$1" "$2" 0 >"$2/sat.log" & a=$!
python "$here/run29.py" "$1" "$2" 1 >"$2/area.log" & b=$!
wait "$a";wait "$b"
python "$here/continue29.py" "$2" register
python "$here/continue29.py" "$2" 0 >"$2/continue_sat.log" & a=$!
python "$here/continue29.py" "$2" 1 >"$2/continue_area.log" & b=$!
wait "$a";wait "$b"
python "$here/stair.py" "$1" "$2" prepare
python "$here/stair.py" "$1" "$2" 0 & a=$!
python "$here/stair.py" "$1" "$2" 1 & b=$!
wait "$a";wait "$b"
for x in arm_0 arm_1 continued_0 continued_1 stair_0 stair_1; do gzip -nc "$2/$x.json" >"$2/$x.json.gz"; done
python "$here/check29.py" "$1" "$2"
