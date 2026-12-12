#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
m=${1:-"$h/../replicas/race_2.json"}
s=${2:-"$h/../replicas/racebest_2_11.csv"}
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT HUP INT TERM
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}local_replay";export PYTHONPATH
python "$h/eligibility.py" "$m" "$s" > "$tmp"
cmp "$h/receipt.json" "$tmp"
(cd "$h" && sha256sum --check SHA256SUMS)
