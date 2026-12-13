#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
case "$2" in
run)
  mkdir "$1"
  (ulimit -t 7; g++ -std=c++17 -O3 -fPIC -shared "$h/span.cpp" -o "$1/span.so")
  ulimit -t 78
  exec python -u "$h/drive.py" "$1" ;;
audit) exec python -u "$h/audit.py" "$1" ;;
*) exit 2 ;;
esac
