#!/usr/bin/env bash
# With the usual Python imports, validate a geometry and reprice actual one-body words.
set -euo pipefail
A=$1; REC=$2; ARM=$3; OUT=$4; SCRIPTS=$5
mkdir -p "$OUT"
DIR=$(dirname "$0")
# Root's physical gap and exact LCU rebase tools stay unchanged.
read -r F T Q < <(python - "$REC" "$ARM" <<'PY'
import json,sys
z=json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["compiler"][0]
print(z["total_T"]-2*z["angle_T_pass"],z["angle_T_pass"],z["total_Q"])
PY
)
python "$SCRIPTS/../controls/onebody_shift.py" "$A" "$OUT/shift.json" \
    --T-pass "$T" --fixed-T "$F" --scored-Q "$Q" --smooth --steps "${OFFSET_STEPS:-8}"
python - "$REC" "$ARM" "$OUT/price.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); arm=sys.argv[2]; rec=r["arms"][arm]
rec["resources"]=rec["compiler"]; rec["archive_sha256"]=rec["output_sha256"]
with open(sys.argv[3],"w") as f: json.dump(r,f,indent=2)
PY
python "$SCRIPTS/lcu_rotate.py" "$A" "$OUT/shift.npz" "$OUT/price.json" "$ARM" "$OUT/rotated" --reprice
python "$SCRIPTS/emit_check.py" "$OUT/rotated/chart.npz" "$OUT/rotated/receipt.json" rotated "$OUT/emit"
H=$(sha256sum "$OUT/rotated/chart.npz" | cut -d' ' -f1)
python "$DIR/audit_geometry.py" "$OUT/rotated/chart.npz" "$OUT/emit" "$OUT/analytic.json" --archive-sha "$H"
