#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${1:?pass pinned evaluator directory}"
src="${2:?use original s13.csv}"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/receipt.json" "$tmp/audit.json"; rmdir "$tmp"' EXIT
(cd "$d" && sha256sum -c SHA256SUMS)
if [ "${3:-}" = full ]; then
  sh "$d/replay.sh" "$PYTHONPATH" "$src" "$tmp/receipt.json"
  cmp "$tmp/receipt.json" "$d/receipt.json"
fi
python "$d/audit.py" "$src" "$d/receipt.json" > "$tmp/audit.json"
cmp "$tmp/audit.json" "$d/audit.json"
