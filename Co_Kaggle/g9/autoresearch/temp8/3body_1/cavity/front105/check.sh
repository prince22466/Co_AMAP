#!/bin/sh
set -eu
src=$(cd "$(dirname "${1:?S13 input}")"; pwd)/$(basename "$1")
ev=$(cd "${2:?pinned local evaluator}" && pwd)
quad=$(cd "${3:?previous quadrilateral control}" && pwd)
solver=$(dirname "$quad"); g9=$(dirname "$solver")
export PYTHONPATH="$ev:$solver:$solver/compact:$g9/seam"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python geom.py "$src" "$quad" | cmp - control.json
python - "$src" <<'PY'
import os,subprocess,sys,tempfile,shutil
from pathlib import Path
src=sys.argv[1]
with tempfile.TemporaryDirectory()as tm:
    p=Path(tm);shutil.copy('geom.py',p);shutil.copy('search.py',p)
    for k in ('mixed','upright','inclined'):
        r=subprocess.check_output([sys.executable,str(p/'search.py'),src,k],cwd=p)
        if r!=Path(k+'.json').read_bytes()or (p/(k+'.csv')).read_bytes()!=Path(k+'.csv').read_bytes():raise ValueError(k+' reproduction')
PY
python audit.py "$src" | cmp - audit.json
echo 'Original material, rational positive, all three full-origin caps and physical witnesses replayed.'

