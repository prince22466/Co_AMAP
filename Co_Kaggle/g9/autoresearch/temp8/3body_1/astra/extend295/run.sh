#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${4:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
mkdir -p "$2"
case "$3" in
  inventory) ulimit -t 25; exec python -u "$h/inventory.py" "$1" "$2" ;;
  *) exit 2 ;;
esac
