#!/usr/bin/env bash
# usage: run.sh S14 R3_FIT R2_RECIPE VERIFIER_PARENT OUT START WORD_BITS
set -euo pipefail
S14=$1; FIT=$2; R2=$3; REF=$4; OUT=$5; START=$6; BITS=$7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$FIT:$R2:$REF:${PYTHONPATH:-}"
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
python -u "$HERE/weighted_pairs.py" --selftest > "$OUT/selftest.log"
for arm in control moderate strong; do
 (
  case "$arm" in control) f=1;; moderate) f=1.5;; strong) f=3;; esac
  python -u "$HERE/weighted_pairs.py" "$START" "$OUT/$arm" --weights "$f" 1 --steps 90 > "$OUT/$arm.log"
  python -u "$FIT/compact_integer.py" --source "$S14" --seed "$OUT/$arm/stage2.npz" \
      --out "$OUT/$arm/rounded" --bits "$BITS" --sweeps 4 > "$OUT/$arm/rounded.log"
 ) &
 pids+=("$!")
done
ec=0; for p in "${pids[@]}"; do wait "$p" || ec=1; done
((ec == 0)) || exit "$ec"
python -u "$FIT/check_compact_words.py" --out "$OUT/official-e2.json" \
 "$OUT/control/rounded/diagnostic_seed.npz" "$OUT/moderate/rounded/diagnostic_seed.npz" \
 "$OUT/strong/rounded/diagnostic_seed.npz" > "$OUT/official-e2.log"
