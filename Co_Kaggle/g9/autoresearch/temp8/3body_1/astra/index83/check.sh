#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="${2:?local_replay path}"
for f in experiment exact; do
 target=receipt.json; test "$f" != exact || target=exact.json
 wanted=$(sha256sum "$target" | cut -d' ' -f1)
 got=$(python "$f.py" "$1" | sha256sum | cut -d' ' -f1)
 test "$wanted" = "$got" || { echo "$f mismatch: $got != $wanted" >&2; exit 1; }
 echo "$f $got"
done
