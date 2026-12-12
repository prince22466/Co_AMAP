#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$h/../weighted901:${4:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
case "$3" in
  trial) mkdir "$2"; ulimit -t 135; exec python -u "$h/ipm.py" "$1" "$2" ;;
  audit) exec python -u "$h/check.py" "$1" "$2" ;;
  *) exit 2 ;;
esac
