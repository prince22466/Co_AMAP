#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
mkdir -p "$2"
ulimit -t 235
exec python -u "$h/carve.py" "$1" "$2"
