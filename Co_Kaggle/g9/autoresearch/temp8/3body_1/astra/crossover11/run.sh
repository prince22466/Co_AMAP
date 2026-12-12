#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
mkdir -p "$1"
case "$2" in
  audit) ulimit -t 3; exec python -u "$h/audit.py" "$1" ;;
  admission) ulimit -t 7; exec python -u "$h/admit.py" "$s/replicas" "$1" ;;
  solve) ulimit -t 40; exec python -u "$h/solve.py" "$1" ;;
  *) exit 2 ;;
esac
