#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${1:?pass the directory containing autoresearch/common/metric_v20.py}"
python "$d/chamber.py" | cmp - "$d/controls.json"
python "$d/verify.py" | cmp - "$d/receipt.json"
(cd "$d" && sha256sum -c SHA256SUMS)
