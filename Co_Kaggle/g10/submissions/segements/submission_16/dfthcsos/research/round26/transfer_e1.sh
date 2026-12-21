#!/usr/bin/env bash
# Exact E1 transfer on a normalized physical FeMoCo archive.
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "usage: transfer_e1.sh PHYSICAL_ARCHIVE TRAINING_TQ_CAP OUTPUT" >&2
  exit 2
fi
physical=$1; tq=$2; out=$3
: "${R24_WIDE:?}"; : "${R25_ONEBODY:?}"; : "${R25_CONTROLS:?}"
mkdir -p "$out"
python "$R25_ONEBODY/polish_e1.py" "$physical" "$out/polished" \
    --rounds 18 --iterations 32 --arms alternating --max-cost-product "$tq" --stop-at-E1 .0175
python "$R25_CONTROLS/price_polished.py" "$out/polished/alternating.npz" "$out/priced.json"
python "$R24_WIDE/emit_check.py" "$out/polished/alternating.npz" "$out/priced.json" r25 "$out/lookup"
python "$R25_CONTROLS/price_polished.py" "$out/polished/alternating.npz" "$out/exact.json" --circuits "$out/lookup"
