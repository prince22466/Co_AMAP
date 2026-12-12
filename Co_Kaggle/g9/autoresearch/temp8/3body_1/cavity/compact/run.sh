#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname "$(dirname "$here")")
csv=${1:?Provide submission_13.csv}; out=${2:?Provide an output directory}; metric=${3:-$base/local_replay}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$metric:$base/seam:$(dirname "$here")${PYTHONPATH:+:$PYTHONPATH}"
python "$here/choose.py" "$csv" "$out/selection.json"
python "$here/control_patch.py" "$out/fixture.json"
python "$here/transfer_patch.py" "$csv" "$out/selection.json" "$out/transfer_patch.json"
python "$here/precision.py" "$csv" "$out/transfer_patch.json" "$out/precision.json"
python "$here/receipt.py" "$csv" "$out"
