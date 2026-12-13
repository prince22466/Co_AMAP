#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base=$(dirname "$(dirname "$here")")
csv=${1:?Provide submission_13.csv}; out=${2:?Provide an output directory}; metric=${3:-$base/local_replay}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$metric:$base/seam:$(dirname "$here")${PYTHONPATH:+:$PYTHONPATH}"
python "$here/test_three.py" > "$out/reference.txt"
python "$here/controls3.py" "$out/controls3.json"
python "$here/screen.py" "$csv" "$out/screen.json"
python "$here/transfer3.py" "$csv" "$out/screen.json" "$out/transfer3.json"
python "$here/certificate.py" "$out/normalized_donor.csv" "$out/transfer3.json" "$out/certificates.json"
python "$here/receipt.py" "$out"
