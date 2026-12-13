#!/bin/sh
set -eu
h=$(CDPATH= cd -- "$(dirname -- "$0")"&&pwd);par=$(dirname "$h");base=$(dirname "$par")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${3:-$base/local_replay}:$base/seam:$par:$par/compact"
mkdir -p "$2";w=$(CDPATH= cd "$2"&&pwd);python "$h/data.py" "$1" "$w";python "$h/embargo.py" "$1" "$w";python "$h/model.py" "$w" 0 & pa=$!;python "$h/model.py" "$w" 1 & pb=$!;wait "$pa";wait "$pb";python "$h/eval.py" "$1" "$w";python "$h/check.py" "$1" "$w"
