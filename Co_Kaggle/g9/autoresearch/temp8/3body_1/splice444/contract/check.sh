#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$d/../sealed:${1:?pass pinned evaluator directory}"
(cd "$d" && sha256sum -c SHA256SUMS)
(cd "$d/../sealed" && sha256sum -c SHA256SUMS)
python - "$d" <<'PY'
import json
from pathlib import Path
import sys
d=Path(sys.argv[1])
part=json.loads((d/'crossed_after_two.json').read_text())
full=json.loads((d/'result.json').read_text())
assert list(part['arms'])==['crossed']
assert all(full['arms']['crossed'][k]==v for k,v in part['arms']['crossed'].items())
sets=[]
for arm,a in full['arms'].items():
    assert a['guarded']['status']==a['relaxed']['status']==0
    assert max(a['guarded']['nit'],a['relaxed']['nit'])<=10000
    dual=a['relaxed']['dual']
    E={(i,j) for i,j,k,w in dual if j>=0}
    assert len(E)==39 and len(dual)==43 and len({u for pair in E for u in pair})==40
    assert not E.intersection({(6,27),(60,65)})
    sets.append(E)
assert not sets[0].intersection(sets[1])
PY
python "$d/audit.py" "$2" "$d/result.json"
