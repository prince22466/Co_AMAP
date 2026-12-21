"""Consolidate fixed-geometry and inactive-completion experimental receipts."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("run",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
data={}
for arm in ("weights","stock","carry","support","support-.25","support-.55","rank-support"):
    record=json.loads((a.run/arm/"receipt.json").read_text())
    out=dict(trajectory=record)
    c=json.loads((a.run/(arm+"-completed")/"receipt.json").read_text())
    for name in c["resource"]:
        c["resource"][name]=[{k:v for k,v in x.items() if k!="batches"} for x in c["resource"][name]]
    out["inactive_completion"]=c
    data[arm]=out
    log=(a.run/(arm+"-completed.log")).read_text().splitlines()[-1]
    assert "PASS: 9 circuits" in log
    (a.out/(arm+"-exact.log")).write_text(log+"\n")
    best=min(c["resource"]["completion"],key=lambda x:x["angle_T_pass"])
    print(arm,repr(record["E2_ha"]),record["resources"][1]["angle_T_pass"],best["angle_T_pass"],best["proxy_lambda52"])
(a.out/"matched.json").write_text(json.dumps(data,indent=2)+"\n")
