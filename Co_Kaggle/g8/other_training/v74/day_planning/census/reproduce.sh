#!/usr/bin/env bash
# Exact-receipt comparison mode. Inputs are existing registered FIT manifests / private engineering receipts.
# Nothing from the other roles or the competition test set is read.
set -euo pipefail
: "${FIT_INDEX:?registered nine FIT scenario index}" "${REFERENCE_DIR:?directory holding nine tr-countXX.json replay receipts}" "${NOTEBOOK:?exact joint R3 notebook}" "${REPO:?simulator checkout}" "${BENCHMARK:?joint R3 benchmark.py beside its helper modules}" "${OUT:?local working output directory}"
PY="${PYTHON:-python}"; HERE="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$OUT/private" "$OUT/by-case"
cases=()
for no in 01 02 03 04 05 06 07 08 09; do
  c=tr-count$no;
  "$PY" "$HERE/run.py" --benchmark "$BENCHMARK" --repo "$REPO" --fit-index "$FIT_INDEX" --notebook "$NOTEBOOK" --reference "$REFERENCE_DIR/$c.json" --case "$c" --out "$OUT/by-case/$c.json" --private-dir "$OUT/private"
  cases+=("$OUT/private/$c.json")
done
"$PY" "$HERE/opening.py" --reference "${cases[@]}" --out "$OUT/opening_aggregates.json"
"$PY" "$HERE/targetability.py" --reference "${cases[@]}" --out "$OUT/opening_geometry.json"
"$PY" "$HERE/summarize.py" --cases "$OUT/by-case/"*.json --openings "$OUT/opening_aggregates.json" --out "$OUT/aggregate.json"
