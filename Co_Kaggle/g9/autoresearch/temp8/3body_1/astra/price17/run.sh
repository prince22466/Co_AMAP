#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);base=$(dirname "$(dirname "$h")");s="$base/research_astra_solver"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
case "$2" in
  run) mkdir "$1"; ulimit -t 75; exec python -u "$h/price17.py" "$base/research_astra_construction/fourier_field/sealed/control" "$1" ;;
  audit) exec python -u "$h/audit.py" "$1" ;;
  *) exit 2 ;;
esac
