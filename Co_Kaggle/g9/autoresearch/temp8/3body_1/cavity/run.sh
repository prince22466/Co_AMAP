#!/bin/sh
# Usage: sh run.sh <submission_13.csv> <writable-output-dir> [metric-import-root]
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname "$here")
csv=${1:?Provide submission_13.csv}; out=${2:?Provide an output directory}; metric=${3:-$base/local_replay}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$metric:$base/seam${PYTHONPATH:+:$PYTHONPATH}"
python "$here/test_cavity.py" > "$out/reference.txt"
python "$here/controls.py" "$out/controls.json"
python "$here/transfer.py" "$csv" "$out/transfer.jsonl" --n 12 20 29 39 --step 5 --offsets five
python "$here/gate.py" "$csv" "$out/transfer.jsonl" "$out/gate.json"
python "$here/matched.py" "$csv" "$out/matched.json"
python "$here/receipt.py" "$out"
