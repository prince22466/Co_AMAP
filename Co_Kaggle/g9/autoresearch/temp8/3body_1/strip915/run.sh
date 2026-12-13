#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname "$0")"&&pwd);base=${3:-$(dirname "$(dirname "$(dirname "$h")")")};s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$h:${4:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
case "$1" in
  trial) mkdir "$2"; ulimit -t 90; exec python -B -u "$h/trial.py" "$base/s13.csv" "$2" ;;
  audit) exec python -B -u "$h/audit.py" "$base/s13.csv" "$2" ;;
  *) exit 2 ;;
esac
