#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${4:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
case "$3" in
  run) mkdir "$2"; ulimit -t 60; exec python -u "$h/experiment.py" "$1" "$s/coupled" "$2" ;;
  audit) exec python -u "$h/audit.py" "$2" ;;
  *) exit 2 ;;
esac
