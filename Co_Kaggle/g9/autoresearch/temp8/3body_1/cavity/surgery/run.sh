#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname "$(dirname "$here")")
csv=${1:?Provide submission_13.csv}; out=${2:?Provide an output directory}; metric=${3:-$base/local_replay}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$metric:$base/seam:$(dirname "$here"):$(dirname "$here")/compact${PYTHONPATH:+:$PYTHONPATH}"
python "$here/cuts.py" "$csv" "$out/cuts.json"
python "$here/verify_duals.py" "$csv" "$out/cuts.json" > "$out/dual_check.txt"
python "$here/exchange.py" "$csv" "$out/cuts.json" "$out/exchange.json"
python "$here/exchange.py" "$csv" "$out/cuts.json" "$out/wide.json" wide
