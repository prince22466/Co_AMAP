"""Audit exact transformed model targets against retained raw measured traces.

No re-fitting. Native raw causal feature rows are not duplicated in the
release; their indexed hashes allow an independent full simulator rebuild.
This auditor checks all transformed target rows, exact measured forks,
trace decompression, frozen manifest, and source row-count/order evidence.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from schema import suffix_labels, GLOBAL_NAMES
from feature_archive import load,HEADS
from collect_dense import HERE,sha,read_manifest
from assemble_dense import verify_forecast
import collect

def check(ok,msg):
    if not ok:raise ValueError(msg)

def audit(root,split):
    index=json.loads((root/"raw_factual_index.json").read_text())
    summary=json.loads((root/"summary.json").read_text())
    phase=json.loads((root/"phase.json").read_text())
    artifacts=json.loads((root/"trace_artifacts.json").read_text())
    rows,x,y,ainfo=load(root,split)
    check(index["split"]==summary["split"]==phase["phase"]==split,"split mismatch")
    check(index["manifest_sha256"]==summary["manifest_sha256"]==phase["manifest_sha256"]==sha(HERE/"manifest.tsv"),"manifest pin mismatch")
    check(index["canonical_factual_sha256"]==ainfo["canonical_factual_sha256"]
          and index["canonical_factual_raw_bytes"]==ainfo["canonical_factual_bytes"]
          and index["canonical_factual_rows"]==ainfo["count"]==len(rows),"raw-source/feature archive mismatch")
    check(sha(root/"pairs.jsonl")==index["canonical_pairs_sha256"],"paired corpus digest mismatch")
    paired=[json.loads(line) for line in (root/"pairs.jsonl").read_text().splitlines()]
    check(len(paired)==summary["paired_alternatives"] and all(r["split"]==split for r in paired),"paired split/count mismatch")
    records={r["case"]:r for r in summary["cases"]}
    cases=[r["case"] for r in read_manifest(HERE/"manifest.tsv") if r["split"]==split]
    check(cases==[r["case"] for r in index["sources"]]==list(records),"case order changed")
    decoded=0
    def raw(case,name):
        nonlocal decoded
        key=f"cases/{case}/{name}";desc=artifacts[key];p=root/desc["packed"]
        check(p.stat().st_size==desc["gzip_bytes"] and sha(p)==desc["gzip_sha256"],"packed trace digest mismatch")
        b=gzip.decompress(p.read_bytes())
        check(len(b)==desc["raw_bytes"] and hashlib.sha256(b).hexdigest()==desc["raw_sha256"],"decoded trace digest mismatch")
        decoded+=1
        return b
    cursor=0;paired_states=set();matched_ticks=0;pristine=0;actual_pairs=0
    for source in index["sources"]:
        case=source["case"];slot=root/"cases"/case
        rec=json.loads((slot/"receipt.json").read_text())
        check(sha(slot/"receipt.json")==source["receipt_sha256"]==records[case]["receipt_sha256"],"receipt digest mismatch")
        check(rec["factual_sha256"]==source["factual_sha256"] and rec["factual_rows"]==source["factual_rows"],"raw factual index mismatch")
        for name,field in (("native_trace.jsonl","trace_sha256"),("native_exogenous.json","exogenous_sha256"),
                           ("native_sensor_observed.json","sensor_observed_sha256"),("paired_trace.json","paired_trace_sha256")):
            check(artifacts[f"cases/{case}/{name}"]["raw_sha256"]==rec[field],"receipt/raw artifact digest mismatch")
        trace=[json.loads(v) for v in raw(case,"native_trace.jsonl").splitlines()]
        exog=json.loads(raw(case,"native_exogenous.json"))
        sensor=json.loads(raw(case,"native_sensor_observed.json"))
        arms=json.loads(raw(case,"paired_trace.json"))
        check(len(trace)==rec["pristine_parent_action_checks"]==rec["end_tick"],"native trace length mismatch")
        pristine+=len(trace);label=suffix_labels(trace)
        count=rec["factual_rows"];now=rows[cursor:cursor+count];xx=x[cursor:cursor+count];yy=y[cursor:cursor+count]
        check(len(now)==count and all(r["case"]==case and r["split"]==split for r in now),"factual provenance wrong case")
        check([(r["tick"],r["ahu"]) for r in now]==sorted((r["tick"],r["ahu"]) for r in now),"factual provenance row order mismatch")
        for r,v,actual in zip(now,xx,yy):
            check(v[GLOBAL_NAMES.index("remaining_steps_to_fixed_cutoff")]==len(trace)-r["tick"],"known countdown mismatch")
            expected=label(r["tick"])
            target=np.asarray([expected[h] if expected[h] is not None else [np.nan]*3 for h in HEADS])
            check(np.allclose(actual,target,atol=1e-12,rtol=1e-12,equal_nan=True),"transformed archive measured target mismatch")
        cursor+=count
        cases_pairs=[p for p in paired if p["case"]==case]
        check(len(cases_pairs)==rec["pairs"],"pair case count mismatch")
        state=rec["pair_state"]
        if state is None:
            check(not cases_pairs and not arms,"unplanned pair")
            continue
        t=state["tick"];base=trace[t:];matched_ticks+=len(base)
        check(arms["noop"]["trace"]==base and arms["noop"]["exogenous"]=={k:v for k,v in exog.items() if int(k)>=t},"no-change full trace mismatch")
        for row in cases_pairs:
            j=row["candidate_index"];alt=arms[f"alt-{j}"]["trace"]
            check(row["incumbent"]["emitted_action_sha256"]==base[0]["action"] and row["challenger"]["emitted_action_sha256"]==alt[0]["action"]
                  and base[0]["action"]!=alt[0]["action"],"distinct first gateway action mismatch")
            check(len(base)==len(alt) and all(a["end"]==b["end"] and a["occ_hash"]==b["occ_hash"] for a,b in zip(base,alt)),"paired exogenous path mismatch")
            verify_forecast(row["incumbent"]);verify_forecast(row["challenger"])
            ev=row["outcome_receipt"]
            for h,n in (("10",10),("48",48),("end",len(base))):
                adv,parts=collect.label(base,alt,n)
                check(adv==row[f"adv_{h}"] and parts==ev[f"outcome_{h}"],"paired measured reward/raw meter mismatch")
            opening=collect.verified_opening(base)
            safety={k:dict(full=collect.safety_window(path),opening_first_hour=collect.safety_window(path[opening:opening+12]) if opening is not None else None)
                    for k,path in (("incumbent",base),("challenger",alt))}
            check(safety==ev["safety"],"paired room-level safety mismatch")
            for role,observed in (("incumbent",sensor),("challenger",arms[f"alt-{j}"]["observed"])):
                r=row[role];lo,hi=r["room_slice"]
                for k,field in ((1,"observed_sensor_next_K"),(2,"observed_sensor_next2_K")):
                    measured=observed.get(str(t+k))
                    check(r[field]==(None if measured is None else measured["temperature"][lo:hi]),"sensor following-call audit mismatch")
            paired_states.add(row["state_id"]);actual_pairs+=1
    check(cursor==len(rows) and actual_pairs==len(paired),"incomplete factual/pair audit")
    check(decoded==len(artifacts),"unverified trace artifacts")
    return dict(split=split,verified_factual_target_rows=cursor,verified_target_heads=cursor*len(HEADS),
                feature_float64_shape=list(x.shape),target_float64_shape=list(y.shape),paired_rows=actual_pairs,
                paired_states=len(paired_states),pristine_ticks=pristine,matched_control_ticks=matched_ticks,
                verified_lossless_trace_artifacts=decoded,raw_factual_sha256=index["canonical_factual_sha256"],
                pooled_archive_sha256=ainfo["archive_sha256"],frozen_model_sha256=phase["frozen_model_sha256"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--split",choices=("train","holdout"),required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    result=audit(a.data,a.split)
    if a.out:a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
