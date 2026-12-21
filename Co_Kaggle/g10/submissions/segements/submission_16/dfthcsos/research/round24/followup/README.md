# Round 24 follow-up: second nonlinear retraction and exact resource audit

Started from the first b7 R33/B59/C28 rotated candidate (SHA
`bd8b8499ae309c4b940a14d577499f8877a15c2e2edada2057b26db0f083065d`).
Use one more nonlinear sweep of up to 22 local L-BFGS iterations per
group and three identical word coefficient refit sweeps in both arms.
The frozen-word control reached **0.430230136 Ha**; the exact re-encoded
candidate reached **0.346503000 Ha** (19.46% below matched control).
Terminal continuous E2 was 0.275711120 Ha, and the arbitrary
fixed dictionary lower bound still rules it out at **0.140536780 Ha**.
The next chemistry gain therefore requires different orbitals, not
just continued refits of the same words.

Use the actual refitted b7 one-body words. The smoothed physical native
offset fit lowers the exact E1 from its initial 0.108000 Ha to
**0.087624 Ha** without changing E2. Rotating paired weighted channels
and their native offsets then lowers measured effective normalization
**71.550602 → 65.089945** with unchanged E1, E2 and gap.
After recompilation, the exact lookup passes **245,760** dirty,
padding, XOR and undo applications at **8,857 forward Toffolis**,
**24,693 total**, scored Q391, peak ANGLE Q120. The independently
audited resource product is **628,441,009.16**, or **5.339562× only
before chemistry rejection**. This leaves **9.14%** below the current
round budget but both molecular errors fail the **0.020 Ha** gates,
so the verified best is still 1.851791×. This is not a full official
verification run.

## Reproduction

Use the first rotated chart and official fixed S14 and hydrated
FeMoCo data as in the other R24 lanes. Add the wide directory and
the Round 18 low-rank helper directory to the usual Python imports.

```sh
python union_retract.py "$S14" "$FIRST_ROTATED" "$OUT/retract2" --steps 22 --sweeps 3
python - "$OUT/retract2" <<'PY'
import json,sys,numpy as np
from pathlib import Path
from teacher_union import costs
d=Path(sys.argv[1])
a=np.load(d/"nonlinear.npz",allow_pickle=False)
p=d/"receipt.json"; j=json.loads(p.read_text())
j["arms"]["nonlinear"]["resources"]=costs(a["actual"],a["w"].shape,int(a["bits"]))
p.write_text(json.dumps(j,indent=2)+"\n")
PY
python onebody_shift.py "$OUT/retract2/nonlinear.npz" "$OUT/retract2/shift.json" \
    --T-pass 8863 --fixed-T 6979 --scored-Q 391 --smooth
python lcu_rotate.py "$OUT/retract2/nonlinear.npz" "$OUT/retract2/shift.npz" \
    "$OUT/retract2/receipt.json" nonlinear "$OUT/rotated2" --reprice
python emit_check.py "$OUT/rotated2/chart.npz" "$OUT/rotated2/receipt.json" rotated "$OUT/lookup2"
python audit.py "$OUT/rotated2/chart.npz" "$OUT/lookup2" "$OUT/audit.json" --forward 8857 \
    --archive-sha 2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d
```

[Matched retraction](retraction.json) · [Offset and dual certificate](shift.json) ·
[Rotation metrics](rotation.json) · [Exact lookup receipt](exact-lookup.json) ·
[Independent audit and file hashes](exact-audit.json)
