#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ "${1:-}" = '--from-source' ]; then
 python "$h/inventory.py" extract . "$tmp/evidence.gz"
 # Compression headers vary by Python; compare exact uncompressed metadata.
 gzip -dc "$tmp/evidence.gz" > "$tmp/a";gzip -dc "$h/evidence.json.gz" > "$tmp/b";cmp "$tmp/a" "$tmp/b"
fi
python "$h/inventory.py" audit "$h/evidence.json.gz" > "$tmp/receipt.json"
cmp "$h/receipt.json" "$tmp/receipt.json"
echo 'Verified archive gate failed; no training or new geometry.'
