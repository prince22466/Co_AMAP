#!/usr/bin/env bash
# Exact lookup/word qualification of a candidate FeMoCo diagnostic archive.
# Requires helpers to have been placed on the existing official import path.
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "usage: qualify.sh DIAGNOSTIC TQ_RECEIPT ARM OUT" >&2
  exit 2
fi
model=$1; receipt=$2; arm=$3; out=$4
: "${R24_CONTROLS:?}"; : "${R24_WIDE:?}"; : "${R25_ONEBODY:?}"; : "${R25_CONTROLS:?}"
mkdir -p "$out"
python - "$model" "$receipt" "$arm" "$out/geometry-price.json" <<'PYTHON'
import json,sys,hashlib
from pathlib import Path
import numpy as np
from teacher_union import costs
arc,src,tag,dst=sys.argv[1:]
old=json.load(open(src))["arms"][tag]
a=np.load(arc,allow_pickle=False)
digest=hashlib.sha256(Path(arc).read_bytes()).hexdigest()
if "archive_sha256" in old:
    assert old["archive_sha256"]==digest
if not old.get("resources"):
    old["resources"]=[costs(a["actual"],a["w"].shape,int(a["bits"]))[0]]
old["archive_sha256"]=digest
old["shape"]=list(a["w"].shape)
Path(dst).write_text(json.dumps(dict(arms={tag:old}),indent=2)+"\n")
PYTHON
receipt="$out/geometry-price.json"
read -r pass fixed scored < <(python - "$receipt" "$arm" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["resources"][0]
a=r["angle_T_pass"]
print(a,r["total_T"]-2*a,r["total_Q"])
PY
)
python "$R24_CONTROLS/onebody_shift.py" "$model" "$out/shift.json" \
    --T-pass "$pass" --fixed-T "$fixed" --scored-Q "$scored" --smooth --steps 0
python "$R24_WIDE/lcu_rotate.py" "$model" "$out/shift.npz" "$receipt" "$arm" "$out/rotated" --reprice
product=$(python - "$out/rotated/receipt.json" <<'PY'
import json,math,sys
d=json.load(open(sys.argv[1]))["resources"][0]
print(math.ceil(d["total_T"]*d["total_Q"]*1.012))
PY
)
python "$R25_ONEBODY/polish_e1.py" "$out/rotated/chart.npz" "$out/polished" \
    --arms alternating --iterations 32 --rounds 18 --stop-at-E1 .0174 --max-cost-product "$product"
python "$R25_CONTROLS/price_polished.py" "$out/polished/alternating.npz" "$out/priced.json"
python "$R24_WIDE/emit_check.py" "$out/polished/alternating.npz" "$out/priced.json" r25 "$out/lookup"
python "$R25_CONTROLS/price_polished.py" "$out/polished/alternating.npz" "$out/exact.json" --circuits "$out/lookup"
