#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${1:?pass S13 csv relative to this directory}"
export PYTHONPATH="${PYTHONPATH:-../../../local_replay}"
python replay.py "$1"
python face_diag.py
