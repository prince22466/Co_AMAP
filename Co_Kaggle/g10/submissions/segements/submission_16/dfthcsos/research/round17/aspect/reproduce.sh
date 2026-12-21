#!/usr/bin/env bash
# Requires the hydrated original FeMoCo FCIDUMP and the exact local S14 input.
set -euo pipefail
shopt -s nullglob
: "${R:?research directory}" "${S14:?pinned S14 archive}" "${B6:?pinned R13 b6 archive}" "${OUT:?output folder}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONPATH="$R/round15/init:$R/round16/general:$R/round16/shape:${PYTHONPATH:-}"
mkdir -p "$OUT"
while read -r name groups width channels alpha beta; do
  d="$OUT/$name-$alpha-$beta"
  python "$R/round16/diverse/coverage_atlas.py" --source "$S14" --incumbent "$B6" --out "$d" \
      --groups "$groups" --width "$width" --channels "$channels" --sweeps 2 --seeds 6 \
      --price "$alpha" --pair-price "$beta"
  words=("$d"/coverage-*.npz)
  test "${#words[@]}" -eq 1
  python "$R/round15/init/check_atlas.py" "${words[0]}" "${words[0]%.npz}.json" "$d/exact" > "$d/exact.log"
done <<'ARMS'
r27 27 23 12 0 0
r27 27 23 12 .06 .5
r27 27 23 12 .08 1
r27 27 23 12 .09 0
r22 22 27 14 0 0
r22 22 27 14 .06 .5
r22 22 27 14 .08 1
r22 22 27 14 .09 0
r20 20 31 15 0 0
r20 20 31 15 .06 .5
r20 20 31 15 .08 1
r20 20 31 15 .12 1
r20 20 31 15 .15 .5
ARMS
python "$R/round17/aspect/shape_rank_audit.py" "$S14" "$OUT/rank-support-audit.json" "$OUT"/r*-*/coverage-*.npz
for arm in r27-.06-.5 r27-.08-1 r22-.06-.5 r22-.08-1 r20-.06-.5 r20-.08-1; do
  d="$OUT/$arm"; words=("$d"/coverage-*.npz)
  python "$R/round16/general/native_completion.py" "${words[0]}" "$d/completion" --rounds 2 --check > "$d/completion.log"
done
