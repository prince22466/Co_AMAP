#!/usr/bin/env bash
# Apply established physical shift and paired-column normalization, then emit and audit the lookup.
set -euo pipefail
A=$1
PRICE=$2
OUT=$3
SHIFT_SOLVER=$4
LCU_SOLVER=$5
PAGE_SOLVER=$6
STEPS=${7:-3}
mkdir -p "$OUT"
read -r T F Q < <(python - "$A" "$PRICE" "$OUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
art,price,output=map(Path,sys.argv[1:])
q=json.loads(price.read_text())
assert hashlib.sha256(art.read_bytes()).hexdigest()==q["archive_sha256"]
j=dict(archive_sha256=q["archive_sha256"],shape=q["shape"],resources=[dict(q,total_Q=q["scored_Q"])])
(output/"plan.json").write_text(json.dumps(dict(arms={"expanded":j}),indent=2)+"\n")
print(q["angle_T_pass"],q["fixed_T"],q["scored_Q"])
PY
)
python "$SHIFT_SOLVER" "$A" "$OUT/shift.json" --T-pass "$T" --fixed-T "$F" --scored-Q "$Q" --smooth --steps "$STEPS"
python "$LCU_SOLVER" "$A" "$OUT/shift.npz" "$OUT/plan.json" expanded "$OUT/rotated"
python "$PAGE_SOLVER" "$OUT/rotated/chart.npz" "$OUT/lookup"
