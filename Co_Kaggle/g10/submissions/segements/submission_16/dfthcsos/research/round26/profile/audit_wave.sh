#!/usr/bin/env bash
# Inputs from the pinned Round 24 controls/wide and Round 25 geometry modules.
set -euo pipefail
A=$1; REC=$2; ARM=$3; OUT=$4; CONTROLS=$5; WIDE=$6; GEOMETRY=$7
mkdir -p "$OUT"
read -r F T Q < <(python - "$REC" "$ARM" <<'PY'
import json,sys
z=json.load(open(sys.argv[1]))["arms"][sys.argv[2]]["compiler"][0]
print(z["total_T"]-2*z["angle_T_pass"],z["angle_T_pass"],z["total_Q"])
PY
)
python "$CONTROLS/onebody_shift.py" "$A" "$OUT/shift.json" \
    --T-pass "$T" --fixed-T "$F" --scored-Q "$Q" --smooth --steps "${OFFSET_STEPS:-0}"
python - "$REC" "$ARM" "$OUT/price.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); arm=sys.argv[2]; rec=r["arms"][arm]
rec["resources"]=rec["compiler"]; rec["archive_sha256"]=rec["output_sha256"]
with open(sys.argv[3],"w") as f: json.dump(r,f,indent=2)
PY
python "$WIDE/lcu_rotate.py" "$A" "$OUT/shift.npz" "$OUT/price.json" "$ARM" "$OUT/rotated" --reprice
python "$WIDE/emit_check.py" "$OUT/rotated/chart.npz" "$OUT/rotated/receipt.json" rotated "$OUT/emit"
H=$(sha256sum "$OUT/rotated/chart.npz" | cut -d' ' -f1)
python "$GEOMETRY/audit_geometry.py" "$OUT/rotated/chart.npz" "$OUT/emit" "$OUT/analytic.json" --archive-sha "$H"
