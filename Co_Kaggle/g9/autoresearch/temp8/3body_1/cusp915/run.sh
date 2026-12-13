#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname "$0")"&&pwd)
base=${3:-$(dirname "$(dirname "$h")")}
s="$base/research_astra_solver"
prev=$(dirname "$h")/strip915
if test -f "$prev/sealed/model.py"; then prev="$prev/sealed"; fi
prev=${5:-$prev}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$prev:${4:-$base/local_replay}:$base/seam:$s:$s/compact:$s/orbits"
case "$1" in
  trial) mkdir "$2"; ulimit -t 45; exec python -B -u "$h/cusp.py" "$base/s13.csv" "$2" "$prev" ;;
  audit) exec python -B -u "$h/audit.py" "$base/s13.csv" "$2" "$prev" ;;
  *) exit 2 ;;
esac
