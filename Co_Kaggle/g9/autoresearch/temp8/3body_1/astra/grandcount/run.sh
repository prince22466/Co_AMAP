#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);mkdir -p "$1";work=$(CDPATH= cd "$1"&&pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
c++ -std=c++17 -O3 -Wall -Wextra "$h/mc.cpp" -o "$work/mc";python "$h/gate.py" "$work" "$work/mc"
