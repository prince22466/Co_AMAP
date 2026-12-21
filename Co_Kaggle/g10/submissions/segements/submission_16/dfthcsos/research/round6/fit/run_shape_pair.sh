#!/usr/bin/env bash
# Matched fixed FeMoCo chemistry diagnostics. No circuits are fitted or scored.
set -euo pipefail
if (( $# < 6 || $# > 7 )); then
  echo "usage: $0 S14_NPZ ROUND3_FIT ROUND2_PACKED_FIT ROUND4_PRECISION VERIFIER_PARENT OUT [STEPS]" >&2
  exit 2
fi
S14=$(realpath "$1"); FIT=$(realpath "$2"); PACKED=$(realpath "$3"); PREC=$(realpath "$4")
VERIFIER_PARENT=$(realpath "$5"); STEPS=${7:-200}
mkdir -p "$6"; OUT=$(realpath "$6")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$FIT:$VERIFIER_PARENT:${PYTHONPATH:-}"
cd "$OUT"
run_fit() {
  local r=$1 b=$2 c=$3 p="r$1-b$2-c$3"; mkdir "$p"
  (
    cd "$p"
    python -u "$FIT/quantized_pursuit.py" --source "$S14" --out start --R "$r" --B "$b" --C "$c" \
      --bits 6 --diagcross --seed 839 --sweeps 1 > start.log
    python -c 'import numpy as np; s=np.load("start/diagnostic_seed.npz",allow_pickle=False);np.savez_compressed("init.npz",U=s["u"],W=s["w"])'
    python -u "$PACKED" --init init.npz --shape "$r" "$b" "$c" --rank 440 --steps "$STEPS" \
        --out continuous.json > continuous.log
    mkdir rounded
    python -u "$PREC" --source "$S14" --files continuous.npz --bits 5 6 8 \
        --save rounded --out rounding.json > rounding.log
    python -u "$FIT/compact_integer.py" --source "$S14" --seed continuous.npz \
        --out b6-native4 --bits 6 --sweeps 4 > b6-native4.log
    python "$FIT/check_compact_words.py" --out official-e2.json start/diagnostic_seed.npz \
        "rounded/$p-p5.npz" "rounded/$p-p6.npz" "rounded/$p-p8.npz" b6-native4/diagnostic_seed.npz > official-e2.log
  )
}
run_fit 27 23 16 & p27=$!
run_fit 24 25 18 & p24=$!
rc=0
for pid in "$p27" "$p24"; do wait "$pid" || rc=1; done
exit "$rc"
