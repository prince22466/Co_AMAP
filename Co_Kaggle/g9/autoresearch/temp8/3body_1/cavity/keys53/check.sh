#!/bin/sh
set -eu
src=${1:?original S13 CSV}; export PYTHONPATH="$(cd "${2:?pinned local evaluator root}" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python ctrl.py "$src" | cmp - controls.json
python -c 'from ctrl import fixture,Path; assert fixture()[1].encode()==Path("fixture.csv").read_bytes()'
python cover.py "$src" | cmp - cover.json
python audit.py "$src" | cmp - audit.json
echo 'Fixture, admitted n52 and both all-nine terminal covers replayed.'

