#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
src=$1; metricdir=$2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
if [ "${3-}" = rebuild ]; then
 PYTHONDONTWRITEBYTECODE=1 python "$d/orbit.py" "$tmp" > "$tmp/log.txt"
 for f in orbit.csv fixed.csv orbit_receipt.json; do cmp "$d/$f" "$tmp/$f"; done
 for f in orbit.json.gz fixed.json.gz; do gzip -cd "$d/$f" > "$tmp/stored.json"; gzip -cd "$tmp/$f" | cmp - "$tmp/stored.json"; done
fi
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$metricdir" python "$d/check.py" "$src" > "$tmp/replayed.json"
cmp "$d/audit.json" "$tmp/replayed.json"; sha256sum "$tmp/replayed.json"
