#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname "$here")
csv=${1:?Provide fixed 41-square CSV}; known=${2:?Provide known 60-square witness CSV}; out=${3:?Provide output directory}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/three${PYTHONPATH:+:$PYTHONPATH}"
# Optional LP finds an integer-valid point-weight cover; exact area refinement
# is independent of its time-limited optimization and of all generated sites.
python "$here/proof.py" "$csv" "$out/coarse.json" 50000 18 2 12
python "$here/area.py" "$csv" "$known" "$out/area.json"
python "$here/verify_capacity.py" "$csv" "$known" "$out/coarse.json" "$out/area.json" "$out/summary.json"
