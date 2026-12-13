#!/bin/sh
set -eu
# Run from the g9-temp8 checkout with the owned s13.csv and pinned local_replay/.
h=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}local_replay";export PYTHONPATH
python "$h/inputs.py" s13.csv > "$tmp/source.in"
cmp "$h/source.in" "$tmp/source.in"
c++ -O2 -Wall -Wextra -Werror -std=c++17 "$h/guard.cpp" -o "$tmp/proof"
"$tmp/proof" 4 < "$tmp/source.in" > "$tmp/result.txt"
cmp "$h/result.txt" "$tmp/result.txt"
grep -q '^CERTIFIED NO PAIR; total visited cells 577952$' "$tmp/result.txt"
python "$h/control.py" s13.csv "$tmp/control174.csv" > "$tmp/control.json"
cmp "$h/control.json" "$tmp/control.json";cmp "$h/control174.csv" "$tmp/control174.csv"
python "$h/audit.py" "$tmp/source.in" "$tmp/control174.csv" > "$tmp/audit.json"
cmp "$h/audit.json" "$tmp/audit.json"
echo 'Verified: both continuous no-pair proofs and all three score routes for the 174-square control.'
