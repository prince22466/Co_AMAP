#!/usr/bin/env bash
# Fixed FeMoCo, use the Round 15 reproducible Python setup first.
set -euo pipefail
: "${R:?research directory}" "${S14:?pinned S14 archive}" "${B6:?pinned R13 b6 archive}" "${OUT:?empty output folder}"
while read -r groups width chans; do
  name="r${groups}b${width}c${chans}"
  python "$R/round15/init/polar_atlas.py" --source "$S14" --incumbent "$B6" --out "$OUT/$name" \
      --arm forest --groups "$groups" --width "$width" --channels "$chans" --sweeps 2 --seeds 6
done <<'SHAPES'
38 17 8
32 19 10
22 27 14
18 33 17
14 43 22
SHAPES
