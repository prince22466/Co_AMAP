"""Audit variable-zone alignment and the same common-state physical receipts."""
import argparse
from datetime import datetime,timedelta
from pathlib import Path
import hashlib
import json
from math import isclose,isfinite
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"campaign2"))
from assemble_campaign import verify_case as verify_scalar, manifest, require, snapshot
from collect_zones import STATE_FIELDS,ACTION_FIELDS,CORNER_FIELDS


def manifest_with_freshness(path):
    fresh=manifest(path)
    old=manifest(HERE.parent/"campaign2/manifest.tsv")
    def city(r): return r["scenario"].split("/")[1].rsplit("_",1)[0]
    def bounds(r):
        reset=datetime.fromisoformat(r["start"])
        # Include latest possible intervention follow-through plus one step.
        return reset,reset+timedelta(minutes=5*(int(r["probe_steps"])+49))
    for a in fresh:
        for b in old:
            if city(a)==city(b):
                a0,a1=bounds(a);b0,b1=bounds(b)
                require(a1<b0 or b1<a0, "Campaign3 overlaps previous campaign's weather exposure")
    return fresh


def expected_zone_names():
    return (set(STATE_FIELDS)|
            {f"{k}_{arm}" for k in ACTION_FIELDS for arm in ("inc","alt")}|
            {f"{k}_{arm}_c{c}" for k in CORNER_FIELDS for arm in ("inc","alt") for c in range(2)})


def verify_zone_rows(rows):
    names=expected_zone_names()
    state={}
    counts={}
    for r in rows:
        n=r["zone_count"]; mask=r["zone_mask"]; z=r["zone_features"]
        require(type(n) is int and n>0 and mask==[1]*n, "invalid ragged zone mask")
        require(set(z)==names and all(len(v)==n and all(isfinite(x) for x in v) for v in z.values()),"room array schema or alignment failure")
        require(n==r["features"]["zone_count"],"room count disagrees with global context")
        require(all(x in (0.,1.) for x in z["vacant_inferred"]), "invalid inferred vacancy")
        require(isclose(sum(z["area_weight"]),1.,rel_tol=1e-8,abs_tol=1e-8) and min(z["area_weight"])>=0.,
                "invalid native area weights")
        for arm in ("inc","alt"):
            require(all(x>=0 for x in z[f"air_{arm}"]) and all(0<=x<=1 for x in z[f"valve_{arm}"]) and
                    all(-1e-12<=x<=1+1e-12 for x in z[f"damper_{arm}"]), "out-of-range projected room quantities")
            require(isclose(sum(z[f"air_{arm}"]),r["features"][f"air_{arm}"],rel_tol=1e-12,abs_tol=1e-12) and
                    isclose(sum(z[f"valve_{arm}"]),r["features"][f"valve_{arm}"],rel_tol=1e-12,abs_tol=1e-12),
                    "global room total differs")
            for c in range(2):
                k=f"{arm}_c{c}"
                # Physical identity in the native first-step model. The two
                # copied thermal terms are obtained by subtraction, not measured meters.
                for net,reheat,air,t,supply in zip(z[f"net_heat_kw_{k}"],z[f"reheat_kw_{k}"],
                                                   z[f"air_{arm}"],z[f"next_K_{k}"],z[f"supply_K_{k}"]):
                    require(isclose(net,air*(supply-t)+reheat,rel_tol=1e-10,abs_tol=1e-10),
                            "native corner thermal identity mismatch")
        constant={k:v for k,v in z.items() if "_alt" not in k}
        key=r["state_id"]
        if key in state:
            require(state[key]==(n,mask,constant),"room order/context/incumbent changed within state")
        else:
            state[key]=(n,mask,constant)
        counts[str(n)]=counts.get(str(n),0)+1
    return counts


def verify_case(preset,rec,rows,mh):
    summary=verify_scalar(preset,rec,rows,mh)
    summary["room_counts_by_candidate"]=verify_zone_rows(rows)
    return summary


def assemble(panel,out,manifest_file,repo):
    mh=hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    summaries={};rows=[]
    out.mkdir(parents=True,exist_ok=True)
    (out/"receipts").mkdir(exist_ok=True)
    for preset in manifest_with_freshness(manifest_file):
        name=preset["case"]; path=panel/name/"receipt.json"
        if not path.is_file():
            raise ValueError(f"{name}: campaign incomplete (missing verified receipt)")
        rec=json.loads(path.read_text())
        data=[json.loads(line) for line in (panel/name/"pairs.jsonl").read_text().splitlines()]
        summaries[name]=verify_case(preset,rec,data,mh)
        (out/"receipts"/f"{name}.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
        rows.extend(data)
    (out/"pairs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    (out/"capture_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    (out/"environment.json").write_text(json.dumps(snapshot(repo),indent=2)+"\n")
    print(f"Verified {len(rows)} native candidate labels with ragged room context across {len(summaries)} cases, "
          f"{sum(x['actual_control_ticks'] for x in summaries.values())} native matched control ticks.")
    print(json.dumps({s:sum(r["split"]==s for r in rows) for s in ("train","holdout")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--repo",type=Path,default=Path.cwd())
    a=p.parse_args()
    assemble(a.panel,a.out,a.manifest,a.repo)
