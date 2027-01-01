#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec 9>>portfolio.lock
flock -n 9 || exit 1
../.venv/bin/python branch_bank.py --out branch_verified --compact --sham --max-anchors 40 --workers 3 --horizon 36 --deadline $(date -u -d '2027-01-01 04:32:00' +%s) > branch_verified.log 2>&1
../.venv/bin/python train_branch.py branch_verified --out branch_verified_model > branch_verified_training.log 2>&1
