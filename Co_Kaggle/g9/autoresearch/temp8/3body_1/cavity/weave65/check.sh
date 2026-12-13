#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${1:?pass the directory containing autoresearch/common/metric_v20.py}"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
python "$d/check.py" "$d" > "$tmp"
cmp "$d/audit.json" "$tmp"
sha256sum "$tmp"
