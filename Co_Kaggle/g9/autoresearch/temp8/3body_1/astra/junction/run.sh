#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${2:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$1";w=$(CDPATH= cd "$1"&&pwd)
python -c "import sys;sys.path.insert(0,r'$h');from probe import *;start(Path(sys.argv[1]))" "$w"
for s in certify independent repair illustration;do python "$h/$s.py" "$w";done
python "$h/actual.py" "$w" "${3:-$base/s13.csv}"
