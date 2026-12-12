#!/usr/bin/env bash
# Run from repository Co_Kaggle/g9.
set -euo pipefail
out=${1:-/tmp/temp8-linkage-replay}
export PYTHONPATH="$PWD:$PWD/../..:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"/{control,production,recut}
python -m autoresearch.temp8.dotty_1.ultra_link.calibrate "$out/control"
python -m autoresearch.temp8.dotty_1.ultra_link.production "$out/production" | tee "$out/production/log"
python -m autoresearch.temp8.dotty_1.ultra_link.recut "$out/production/report.json" "$out/recut" | tee "$out/recut/log"
