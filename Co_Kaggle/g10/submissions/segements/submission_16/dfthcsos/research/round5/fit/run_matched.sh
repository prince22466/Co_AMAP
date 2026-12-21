#!/usr/bin/env bash
# Run from the repository root or pass explicit file arguments.
set -euo pipefail
if (( $# != 6 )); then
  echo "usage: $0 S14 R3_FIT R4_RELOCATE R2_PACKED_FIT OUT BITS" >&2
  exit 2
fi
S14=$1; FIT=$2; RELOCATE=$3; PACKED=$4; OUT=$5; BITS=$6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$FIT:${PYTHONPATH:-}"
mkdir -p "$OUT"
cd "$OUT"
python -u "$FIT/quantized_pursuit.py" --source "$S14" --out early --R 24 --B 25 --C 18   --bits "$BITS" --diagcross --seed 839 --sweeps 1 > early.log
run_arm(){
  local arm=$1
  case $arm in
  cross-only|fixed)
    python -u "$RELOCATE" --source "$S14" --seed-npz early/diagnostic_seed.npz       --out "$arm" --method "$arm" --steps 4 --proposals 28 --swaps 2 > "$arm.log"
    ;;
  lattice)
    python -u "$FIT/compact_integer.py" --source "$S14" --seed early/diagnostic_seed.npz       --out "$arm" --bits "$BITS" --sweeps 4 > "$arm.log"
    ;;
  esac
  if [[ $arm != fixed ]]; then
    python -c 'import numpy as np,sys;p=np.load(sys.argv[1]);np.savez_compressed(sys.argv[2],U=p["u"],W=p["w"])' \
      "$arm/diagnostic_seed.npz" "$arm-continuous-input.npz"
    python -u "$PACKED" --init "$arm-continuous-input.npz" --shape 24 25 18 --rank 440 \
      --steps 350 --out "$arm-continuous.json" > "$arm-continuous.log"
    python -u "$FIT/compact_integer.py" --source "$S14" --seed "$arm-continuous.npz" \
      --out "$arm-requantized" --bits "$BITS" --sweeps 4 > "$arm-requantized.log"
  fi
}
pids=()
for arm in cross-only fixed lattice; do run_arm "$arm" & pids+=("$!"); done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
((rc==0)) || exit "$rc"
python "$FIT/check_compact_words.py" --out official-e2.json \
  early/diagnostic_seed.npz \
  fixed/diagnostic_seed.npz cross-only/diagnostic_seed.npz lattice/diagnostic_seed.npz \
  cross-only-requantized/diagnostic_seed.npz lattice-requantized/diagnostic_seed.npz
