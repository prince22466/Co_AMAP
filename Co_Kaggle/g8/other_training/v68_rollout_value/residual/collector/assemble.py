"""Audit and assemble all prespecified cases, including zero-activation receipts."""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/"collector"))
from environment import snapshot
from collect import COMPONENTS, V68_SHA256


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def manifest(path):
    with path.open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    require(len(rows)==len({r["case"] for r in rows}) and bool(rows),"duplicate/empty manifest")
    train=[r for r in rows if r["split"]=="train"]
    test=[r for r in rows if r["split"]=="holdout"]
    require(train and test and len(train)+len(test)==len(rows),"invalid split")
    def location(r):
        l,w=r["scenario"].split("/")
        return l,w,w.rsplit("_",1)[0]
    cities={location(r)[2] for r in train}
    layouts={location(r)[0] for r in train}
    strips={location(r)[1] for r in train}
    for r in test:
        l,w,c=location(r)
        require(w not in strips,"weather strip leakage")
        require(r["cohort"]==(
            "known layout, known city" if l in layouts and c in cities else
            "known layout, unseen city" if l in layouts else
            "unseen layout, known city" if c in cities else "unseen layout and city"),"incorrect test cohort")
    for a in train:
        for b in test:
            if location(a)[2]!=location(b)[2]:
                continue
            # Conservatively include both possible horizons and one offset tick.
            x,y=[datetime.fromisoformat(r["start"]) for r in (a,b)]
            xe,ye=[z+timedelta(minutes=5*(int(r["probe_steps"])+49)) for z,r in ((x,a),(y,b))]
            require(xe<y or ye<x,"overlapping same-city weather exposure")
    return rows


def verify_case(entry, rec, pairs, manifest_sha):
    require(rec["manifest_sha256"]==manifest_sha and rec["notebook_sha256"]==V68_SHA256,"unexpected pin")
    require(rec["scenario"]==entry["scenario"] and rec["seed"]==int(entry["seed"])
            and rec["probe_steps"]==int(entry["probe_steps"]) and rec["max_samples"]==int(entry["samples"])
            and rec["target_load"]==entry["target_load"] and rec["pristine_parent_action_checks"]==rec["end_tick"],
            "receipt/manifest mismatch")
    require(datetime.fromisoformat(rec["actual_start"])==datetime.fromisoformat(entry["start"]),
            "reset time mismatch")
    require(rec["pairs"]==len(pairs)==len(rec["rows"]) and rec["selected"]==len(pairs)+rec["emitted_noops"]
            and rec["selected"]<=rec["max_samples"],"sample count mismatch")
    require(len({(r["tick"],r["ahu"]) for r in pairs})==len(pairs),"duplicate sample")
    H=rec["horizon"]
    for row,item in zip(pairs,rec["rows"]):
        require(row["case"]==entry["case"] and row["split"]==entry["split"] and
                row["layout"]+"/"+row["weather"]==entry["scenario"] and row["reset_at"]==entry["start"],
                "row metadata mismatch")
        require(row["load"] in ("cool-only","heat-only","mixed") and
                entry["target_load"] in ("any",row["load"]),"unexpected load")
        require(item["tick"]==row["tick"] and item["ahu"]==row["ahu"] and item["matched_noop_steps"]==H
                and tuple(item["components"])==COMPONENTS,"pair evidence mismatch")
        require(len(row["x"])==7 and all(isfinite(x) and abs(x)<=8 for x in row["x"])
                and all(isfinite(x) for x in row["features"].values()),"invalid feature")
        require(datetime.fromisoformat(item["actual_followthrough_end"]) ==
                datetime.fromisoformat(item["actual_intervention_end"])+timedelta(minutes=5*(H-1)),
                "window length mismatch")
        for which in ("incumbent","challenger"):
            val=row[f"score_{which}"]
            parts=row[f"{which}_parts"]
            require(isfinite(val) and val==max(parts["total_by_corner"])
                    and isclose(parts["operating"]+parts["terminal"],val,rel_tol=1e-12,abs_tol=1e-14),
                    "original score incoherent")
        for n in (10,48):
            if n>H:
                require(f"adv_{n}" not in row,"unobserved long label")
                continue
            a,b=item[f"outcome_{n}"]["challenger"],item[f"outcome_{n}"]["incumbent"]
            delta=item[f"outcome_{n}"]["delta"]; den=sum(b[:3])
            require(den>1e-12 and item[f"outcome_{n}"]["n"]==n and isclose(den,item[f"outcome_{n}"]["relative_to_incumbent_total"],rel_tol=1e-12),"invalid normalization")
            require(len(a)==len(b)==len(delta)==7 and all(isclose(v-u,w,rel_tol=1e-11,abs_tol=1e-14) for v,u,w in zip(a,b,delta)),
                    "raw totals disagree")
            require(len(row[f"adv_{n}"])==3 and all(isclose(v/den,w,rel_tol=1e-11,abs_tol=1e-14)
                         for v,w in zip(delta[:3],row[f"adv_{n}"])),"label mismatch")
    return {"selected":rec["selected"],"pairs":len(pairs),"noops":rec["emitted_noops"],
            "native_matched_control_ticks":len(pairs)*H,"mode_counts":{m:sum(r["load"]==m for r in pairs)
                         for m in ("heat-only","cool-only","mixed")}}


def assemble(panel,out,manifest_file,repo):
    rows=[]; summary={}
    out.mkdir(parents=True,exist_ok=True)
    (out/"receipts").mkdir(exist_ok=True)
    mh=hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    for entry in manifest(manifest_file):
        name=entry["case"]
        rec=json.loads((panel/name/"receipt.json").read_text())
        data=[json.loads(line) for line in (panel/name/"pairs.jsonl").read_text().splitlines()]
        summary[name]=verify_case(entry,rec,data,mh)
        (out/"receipts"/f"{name}.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
        rows.extend(data)
    (out/"pairs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    (out/"environment.json").write_text(json.dumps(snapshot(repo),indent=2)+"\n")
    (out/"capture_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    print("Pairs",len(rows),"training",sum(r["split"]=="train" for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True,help="case output directory")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"panel.tsv")
    p.add_argument("--repo",type=Path,default=Path.cwd())
    a=p.parse_args()
    assemble(a.panel,a.out,a.manifest,a.repo)
