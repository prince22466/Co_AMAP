#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname "$(dirname "$here")");parent=$(dirname "$here")
csv=${1:?Provide submission_13.csv}; out=${2:?Provide output directory}; metric=${3:-$base/local_replay}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$metric:$base/seam:$parent:$parent/compact${PYTHONPATH:+:$PYTHONPATH}"
python "$here/test_modes.py" "$csv" "$out"
python "$here/verify_modes.py" "$csv" "$out"
