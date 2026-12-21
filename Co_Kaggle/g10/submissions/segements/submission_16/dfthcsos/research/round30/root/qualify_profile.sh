#!/usr/bin/env bash
# Prepare an exact FeMoCo profile checkpoint and qualify its actual ANGLE table.
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "usage: qualify_profile.sh RAW FIT_RECEIPT ARM OUT" >&2
  exit 2
fi
: "${NORMALIZE_LIGHT:?R26 normalization script}"
: "${QUALIFY_WIDE:?R29 exact physical qualifier}"
: "${ORTHOGONAL_LCU:?R29 lossless fixed-word cost refinement}"
raw=$1;receipt=$2;arm=$3;out=$4
python "$NORMALIZE_LIGHT" "$raw" "$receipt" "$arm" "$out/physical"
bash "$QUALIFY_WIDE" "$out/physical/chart.npz" "$out/integrated"
python "$ORTHOGONAL_LCU" "$out/integrated/polished/alternating.npz" \
  "$out/integrated/exact/receipt.json" "$out/rotated" --steps 60
