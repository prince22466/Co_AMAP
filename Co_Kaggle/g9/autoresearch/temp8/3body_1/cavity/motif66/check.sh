#!/bin/sh
set -eu
src=${1:?original S13 CSV}; export PYTHONPATH="$(cd "${2:?pinned local evaluator root}" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python audit.py "$src" "${3:-}" | cmp - audit.json
echo 'Coordinate-free source graph, physical gate and stopped-branch diagnostic verified.'

