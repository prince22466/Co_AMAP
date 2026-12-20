#!/usr/bin/env bash
# Original FeMoCo only. This does not produce a submission.
set -euo pipefail
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if (($# != 4)); then
  echo "usage: $0 Co_Kaggle/g10 ROUND3_FIT_SCRIPTS ROUND3_BUDGET_SCRIPTS OUTPUT" >&2
  exit 2
fi
G10=$(realpath "$1"); FIT=$(realpath "$2"); BUDGET3=$(realpath "$3")
mkdir -p "$4"; OUT=$(realpath "$4")
cd "$OUT"
SOURCE="$G10/submissions/segements/submission_14/dfthcsos/submission.npz"
RECIPE="$G10/submissions/segements/submission_16/dfthcsos/research/round2/recipe"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$FIT:$G10/competition_material/google-verifiable-quantum-circuit-compilation:${PYTHONPATH:-}"
inputs=()
for spec in '18 30 24 5' '24 25 18 5' '35 15 12 5' '53 11 8 6'; do
  read -r R B C bits <<< "$spec"
  p="r$R-b$B-c$C-p$bits"
  inputs+=("$p/continuous.npz")
  (
    if [[ ! -s "$p/diagnostic_seed.npz" ]]; then
      python -u "$FIT/quantized_pursuit.py" --source "$SOURCE" --out "$p" --R "$R" --B "$B" --C "$C" \
        --bits "$bits" --diagcross --seed 839 --sweeps 1 > "$p.greedy.log"
    fi
    if [[ ! -s "$p/continuous.npz" ]]; then
      python -c 'import numpy as np,sys; p=np.load(sys.argv[1]); np.savez_compressed(sys.argv[2],U=p["u"],W=p["w"])' \
        "$p/diagnostic_seed.npz" "$p/init.npz"
      python -u "$RECIPE/packed_fit.py" --init "$p/init.npz" --shape "$R" "$B" "$C" --rank 440 \
        --steps 120 --out "$p/continuous.json" > "$p.continuous.log"
    fi
  ) &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
((rc == 0)) || exit "$rc"
mkdir -p precision
python "$HERE/precision_compare.py" --source "$SOURCE" --files "${inputs[@]}" --bits 4 5 6 7 8 \
  --save precision --out precision_compare.json > precision_compare.log
python "$BUDGET3/resource_budget.py" --g10 "$G10" \
  precision/r18-b30-c24-p5.npz:5 precision/r24-b25-c18-p5.npz:5 \
  precision/r35-b15-c12-p5.npz:5 precision/r53-b11-c8-p6.npz:6 > gray_budget.jsonl
python "$FIT/check_compact_words.py" --out official_word_control.json \
  precision/r18-b30-c24-p5.npz precision/r24-b25-c18-p5.npz

