#!/bin/bash
# Reproduction helper. Set current approved compute.json in this directory.
# A4_REPO, A4_PYTHON, A4_RESULTS and A4_REFERENCE are optional explicit paths.
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd)
REPO="${A4_REPO:-$(git -C "$P" rev-parse --show-toplevel)}"
PY="${A4_PYTHON:-python}"
RESULTS="${A4_RESULTS:-$P/results}"
deadline=$1;shift
if [ "$#" -gt 4 ];then echo 'maximum four concurrent trials' >&2;exit 1;fi
mkdir -p "$RESULTS/notebooks"
RESULTS=$(cd "$RESULTS" && pwd)
REFERENCE=()
if [ -n "${A4_REFERENCE:-}" ];then REFERENCE=(--reference "$A4_REFERENCE");else REFERENCE=(--no-reference);fi
for m in "$@"; do
 [ -f "$RESULTS/notebooks/V82_A4_$m.ipynb" ] || "$PY" "$P/build_for_mode.py" "$m" "$RESULTS/notebooks/V82_A4_$m.ipynb" "$REPO"
done
pids=()
for m in "$@";do
  ( cd "$REPO"; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "$PY" "$P/run.py" --mode v83 --steps 4109 --deadline "$deadline" --out "$RESULTS/SG7_${m}_4109" --notebook "$RESULTS/notebooks/V82_A4_$m.ipynb" "${REFERENCE[@]}" ) >"$RESULTS/SG7_${m}_4109.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit "$rc"
