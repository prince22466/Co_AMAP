#!/usr/bin/env bash
# Exact local word and lookup qualification for a new fixed FeMoCo geometry.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "usage: qualify_wide.sh NORMALIZED_PHYSICAL_ARCHIVE OUT" >&2
  exit 2
fi
model=$1;out=$2
: "${ORIENTED_PAGES:?path to R28 oriented_pages.py}"
: "${POLISH_E1:?path to R25 polish_e1.py}"
mkdir -p "$out"
python "$ORIENTED_PAGES" "$model" "$out/static" --J 5
cap=$(python - "$out/static/receipt.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['plans'][0]['cost_TQ']+16000)
PY
)
python "$POLISH_E1" "$model" "$out/polished" --arms alternating --iterations 32 --rounds 22 --stop-at-E1 .01965 --max-cost-product "$cap"
python "$ORIENTED_PAGES" "$out/polished/alternating.npz" "$out/exact" --J 5 --emit
