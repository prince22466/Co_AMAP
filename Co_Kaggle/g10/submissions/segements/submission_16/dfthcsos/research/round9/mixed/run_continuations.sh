#!/usr/bin/env bash
# See MIXED_CONTINUATION.md for PYTHONPATH and input details.
set -euo pipefail
if (( $# != 3 )); then
  echo "usage: $0 S14_NPZ R8_EARLY_OUTPUT OUT" >&2
  exit 2
fi
SRC=$(realpath "$1"); R8=$(realpath "$2")
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$3"; OUT=$(realpath "$3")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$OUT"
for a in control sensitivity; do
  mkdir "$a"
  (
    cd "$a"
    START="$R8/matched-$a"
    ARGS=(--source "$SRC" --early "$START/diagnostic_seed.npz" --early-receipt "$START/receipt.json")
    python -c 'import numpy as np,sys;s=np.load(sys.argv[1]);np.savez_compressed("init.npz",U=s["u"],W=s["w"])' "$START/diagnostic_seed.npz"
    python -m packed_fit --init init.npz --shape 24 25 18 --rank 440 --steps 350 --out continuous.json
    python "$HERE/frozen_chart.py" "${ARGS[@]}" --steps 180 --out chart.json
    python "$HERE/mixed_continue.py" "${ARGS[@]}" --sweeps 8 --out native8
    python "$HERE/mixed_continue.py" "${ARGS[@]}" --proposal continuous.npz --out proposal350-native4
    python "$HERE/mixed_continue.py" "${ARGS[@]}" --proposal chart.npz --out chart180-native4
  ) > "$a/run.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
