"""Audit the historical pooled V74 benchmark, without treating known FIT as holdout.

Local raw receipts are required; do not commit them. This checks historical
notebook identities, input artifacts, pairing, weighted sum and action hashes,
and separately computes uncensored opening windows from actual reward arrays.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

CASES=tuple(f"tr-count{i:02d}" for i in range(1,10))
PRIMARY={"tr-count01","tr-count04","tr-count05","tr-count07"}
FITTED={"tr-count01","tr-count02","tr-count04","tr-count05","tr-count07","tr-count08"}
CALIBRATED=set(CASES)-FITTED
V71="6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456"
V73="fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2"
R3="9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee"
POOLED="57a6995178809bb1d23f026affe0fd085c44c878d02981ae35ae5fac6f7e6934"
INTERVAL={
    "fairbanks":"3c8c6e3182c072352d4312ad999657670878e1dadab998ffdd91dacea149d45f",
    "phoenix":"1e71d3b5bb75fb9abeb27d363af9cd80f3323329ee914bbb7c5c9239ffff09f4",
    "singapore":"899f4b2a9e6936f5042a4616d87d9c2b0db27a5d53e7355f095f621a321a19c9",
}
N=2592

def require(test,reason):
    if not test: raise ValueError(reason)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def valid_receipt(receipt,case,pin,source_pins):
    require(receipt["case"]==case and receipt["steps"]==N,f"{case}: wrong receipt")
    require(receipt["notebook_sha256"]==pin,f"{case}: unexpected comparator/candidate notebook pin")
    require(receipt["source_pins"]==source_pins,f"{case}: wrong input pins")
    require(receipt["actual_label_timeline_verified"],f"{case}: label check absent")
    m=receipt["metrics"]
    require(math.isclose(m["loss"], math.fsum(m[k] for k in ("energy","carbon","comfort")),
                         abs_tol=1e-14, rel_tol=0),f"{case}: inconsistent score components")
    h=hashlib.sha256()
    step=receipt["local_step_receipts"]
    require(len(step)==N,f"{case}: incomplete action replay")
    for s in step: h.update(bytes.fromhex(s["action"]))
    require(h.hexdigest()==m["action_sha256"],f"{case}: action digest mismatch")
    return m

def opening_starts(rooms,day,n=12):
    """First observed occupied tick of each day after >=60 min known vacancy.

    Do not count already-occupied episode starts or days where a full requested
    interval was not recorded. Do not relabel an afternoon reopening as opening
    if that day's first observed occupation was left-censored.
    """
    occupied=(rooms[:,:,0]>0).any(axis=1)
    starts=[]
    for d in np.unique(day):
        ii=np.flatnonzero(day==d)
        jj=ii[occupied[ii]]
        if not len(jj): continue
        i=int(jj[0])
        if i<12 or occupied[i-12:i].any(): continue
        if i+n<=int(ii[-1])+1: starts.append(i)
    return starts

def degree_minutes(rooms,starts,n):
    if not starts: return 0.
    z=np.concatenate([rooms[i:i+n] for i in starts])
    dev=np.maximum(0.,np.maximum(z[:,:,2]-z[:,:,1],z[:,:,1]-z[:,:,3]))
    return float((z[:,:,0]*dev).sum()*5.)

def main(a):
    require(sha(a.notebook)==POOLED,"historical pooled notebook SHA changed")
    require(sha(a.aggregate)=="c705b8689a330336b64fc340043d2ec0c18f4fec6a1982cfe064ec505c5f928b","historical aggregate SHA changed")
    public=read(a.aggregate)
    original={k:{v["case"]: v for v in group["pairs"]} for k,group in public["comparisons"].items()}
    rows=read(a.index)["records"]
    require(len(rows)==len(CASES) and {r["scenario"]["id"] for r in rows}==set(CASES),"unexpected duplicated/missing FIT index cases")
    results={}
    for rec in rows:
        meta=rec["scenario"];c=meta["id"]
        require(meta["split"]=="train" and rec["notebook_sha256"]==V71,"FIT capture role or parent changed")
        require((meta["generator_module_dir"] is not None)==(c in FITTED),"schedule-family role mismatch")
        capture=a.index.parent/rec["relative_npz"]
        require(sha(capture)==rec["data_sha256"] and sha(meta["config_path"])==meta["config_sha256"],"FIT data/config digest mismatch")
        require(all(sha(k)==v for k,v in meta["input_hashes"].items()),"FIT input digest mismatch")
        pins={"capture_sha256":rec["data_sha256"],"config_sha256":meta["config_sha256"]}
        with np.load(capture,allow_pickle=False) as f:
            clk=f["decision_time"][:N].astype("datetime64[m]")
            require(np.all(np.diff(clk)==np.timedelta64(5,"m")),"clock gap")
            day=(clk+np.timedelta64(5,"m")).astype("datetime64[D]")
            occ=f["count_action"][:N].copy()
            labels=f["room_names"].copy()
        cand=a.candidate/f"{c}.json"
        cv=read(cand); cm=valid_receipt(cv,c,POOLED,pins)
        with np.load(cand.with_suffix(".private-npz.npz"),allow_pickle=False) as f:
            cr=f["rooms"].copy()
            cn=f["room_names"].copy()
        require(np.array_equal(cn,labels) and np.array_equal(cr[:,:,0],occ),"candidate reward labels changed")
        out={}
        for arm,bp,pin in (
            ("v73",a.v73/f"result-{c}-v73.json",V73),
            ("joint_r3",(a.primary if c in PRIMARY else a.remaining)/f"{c}.json",R3),
            ("crossfit_interval",a.interval/f"{c}.json",INTERVAL[meta["climate"]])):
            b=read(bp); bm=valid_receipt(b,c,pin,pins)
            require(bm["occupancy_and_time_sha256"]==cm["occupancy_and_time_sha256"],"matched label timing differs")
            with np.load(bp.with_suffix(".private-npz.npz"),allow_pickle=False) as f:
                br=f["rooms"].copy()
                require(np.array_equal(f["room_names"],cn),"room assignment mismatch")
            require(np.isfinite(cr).all() and np.isfinite(br).all() and np.array_equal(br[:,:,[0,2,3]],cr[:,:,[0,2,3]]),"label/bounds pair differs")
            row=original[arm][c]
            require(row["baseline_sha256"]==pin and row["candidate_sha256"]==POOLED,"public notebook pin differs")
            for k in ("loss","energy","carbon","comfort"):
                require(row["baseline"][k]==bm[k] and row["candidate"][k]==cm[k],"public score differs")
            steps=zip(b["local_step_receipts"],cv["local_step_receipts"])
            changed=sum(x["action"]!=y["action"] for x,y in steps)
            require(changed==row["changed"],"public changed-actions count differs")
            op={}
            for n in (3,12):
                starts=opening_starts(br,day,n)
                op[str(n*5)]={"uncensored_windows":len(starts),"published_windows":row["opening"][str(n*5)]["windows"],
                    "baseline_degree_person_minutes":degree_minutes(br,starts,n),
                    "candidate_degree_person_minutes":degree_minutes(cr,starts,n)}
            out[arm]=op
        results[c]=out
    summary={}
    for arm in original:
        summary[arm]={}
        for n in ("15","60"):
            values=[r[arm][n] for r in results.values()]
            summary[arm][n]={k:math.fsum(v[k] for v in values) for k in values[0]}
    print(json.dumps({"scope":"Known FIT historical receipt audit, not a held-out test",
       "model_pin":POOLED,"aggregate_pin":sha(a.aggregate),"fit_cases":sorted(FITTED),"calibration_cases":sorted(CALIBRATED),
       "cases_verified":len(results),"distinct_candidate_actions":len(results)*N,
       "uncensored_opening_summary":summary,"opening_by_case":results},indent=2,sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("notebook","aggregate","index","primary","remaining","v73","interval","candidate"):
        p.add_argument("--"+k,required=True,type=Path)
    main(p.parse_args())
