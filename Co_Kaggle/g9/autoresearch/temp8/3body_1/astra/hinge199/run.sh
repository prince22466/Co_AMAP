#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
mkdir -p "$1"
case "$2" in
  graph) ulimit -t 25; exec python -u "$h/graph.py" "$s/archive_branch/seed_199_s6.csv" "$1" ;;
  events) ulimit -t 55; exec python -u "$h/events.py" "$s/archive_branch/seed_199_s6.csv" "$1" ;;
  *) exit 2 ;;
esac
