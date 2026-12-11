#!/bin/sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python replay.py "$1" > checked_main.json; cmp checked_main.json receipt.json
python layer13.py > checked_layer.json; cmp checked_layer.json layer13.json
sha256sum receipt.json layer13.json
