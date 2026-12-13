#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="${1:?local replay path}"
for pair in 'material receipt' 'budget budget'; do
 set -- $pair
 got=$(python "$1.py" | sha256sum | cut -d' ' -f1)
 want=$(sha256sum "$2.json" | cut -d' ' -f1)
 test "$got" = "$want"
 echo "$1 $got"
done
