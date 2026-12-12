#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname "$(dirname "$here")");parent=$(dirname "$here")
csv=${1:?Provide submission_13.csv}; cuts=${2:?Provide surgery/cuts.json}; out=${3:?Provide an output directory}; metric=${4:-$base/local_replay}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$metric:$base/seam:$parent:$parent/compact:$parent/surgery:$parent/three${PYTHONPATH:+:$PYTHONPATH}"
python "$here/test_refill.py" "$csv" "$cuts" "$out"
python "$here/verify_refill.py" "$out"
