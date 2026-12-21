"""Combine Round 9 measured arms into a portable mixed-grid manifest."""
from pathlib import Path
import json
import sys

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
arms=["control","sensitivity"]
lanes=["native8","proposal350-native4","chart180-native4"]
def read(p):
    return json.loads(p.read_text())

d={"scope":"R24/B25/C18 b6 fixed FeMoCo, matched word-only E2 and exact emitted resource checks. Not a submission.",
   "projected_rank":440,"continued_lanes":{k:{} for k in lanes}}
for arm in arms:
    a=root/arm
    base=read(a/"continuous.json")
    chart=read(a/"chart.json")
    d.setdefault("fixed_integral_sha256",base["official_integrals_sha256"])
    assert base["official_integrals_sha256"]==d["fixed_integral_sha256"]
    assert d["fixed_integral_sha256"]=="e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
    assert base["history"][-1]["step"]==350 and chart["history"][-1]["step"]==180
    d.setdefault("proposal_controls",{})[arm]={"unrestricted":base,"coarse_frozen":chart}
    for l in lanes:
        row=read(a/l/"receipt.json")
        assert len(row["trajectory"])==(9 if l=="native8" else 5)
        d["continued_lanes"][l][arm]=row

(root/"mixed-continuation.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
for l,rows in d["continued_lanes"].items():
    c,s=(rows[k] for k in arms)
    ec,es=(r["metrics"]["error_2"] for r in (c,s))
    tc,ts=(r["lookup"]["angle_T_pass"] for r in (c,s))
    print(f"| {l} | {ec:.6f} | {es:.6f} | {es/ec-1:+.2%} | {tc:,} | {ts:,} |")
