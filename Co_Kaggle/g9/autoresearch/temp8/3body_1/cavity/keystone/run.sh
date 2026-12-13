#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd);par=$(dirname "$here");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact:$par/buckle${PYTHONPATH:+:$PYTHONPATH}"
python "$here/unload.py" "${1:?original CSV}" "${2:?output directory}"
python "$here/panels.py" "$1" "$2"
python "$here/algebra.py" "$1" "$2"
python "$here/check.py" "$1" "$2"
