#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${1:?pass the directory containing autoresearch/common/metric_v20.py}"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/control.csv" "$tmp/interlock.csv" "$tmp/receipt.json" "$tmp/witnesses.json"; rmdir "$tmp"' EXIT
python "$d/construct.py" "$tmp"
for arm in interlock control; do cmp "$d/$arm.csv" "$tmp/$arm.csv"; done
python "$d/check.py" "$tmp" > "$tmp/receipt.json"
cmp "$d/receipt.json" "$tmp/receipt.json"
python "$d/witnesses.py" "$tmp" > "$tmp/witnesses.json"
cmp "$d/witnesses.json" "$tmp/witnesses.json"
sha256sum "$tmp/receipt.json"
