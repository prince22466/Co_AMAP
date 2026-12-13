#!/bin/sh
set -eu
src=${1:?original S13 CSV}; export PYTHONPATH=${2:?pinned local evaluator root}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1
python run.py "$src" | cmp - receipt.json
python check.py "$src" | cmp - audit.json
echo 'Quarter-turn fixtures, source admission and closed continuous pivot exclusion replayed.'

