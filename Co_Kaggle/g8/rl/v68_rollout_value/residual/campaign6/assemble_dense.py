"""Verify C6 raw receipts and assemble strictly separate train/test data."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import math
import numpy as np
from collect_dense import HERE, read_manifest, sha, write_jsonl, source_record
from schema import (FEATURE_SCHEMA, FOCAL_ZONE_NAMES, CANDIDATE_NAMES,
                    validate_features, measured_labels, suffix_labels)
import collect

def read(path):
    return [json.loads(v) for v in path.read_text().splitlines() if v]

def close(a,b):
    if a is None or b is None:
        return a is None and b is None
    return np.allclose(a,b,rtol=1e-10,atol=1e-12)

def check_labels(row, expected):
    for k,v in expected.items():
        if k=="normalizer":
            collect.check(all(close(row[k][n],v[n]) for n in v),"normalizer mismatch")
        else:
            collect.check(close(row[k],v),"absolute measured/Bellman label mismatch: "+k)

def verify_forecast(row):
    validate_features(row)
    x=np.asarray(row["focal_zone_features"],dtype=float)
    col=lambda name:x[:,FOCAL_ZONE_NAMES.index(name)]
    a=np.asarray(row["candidate_features"],dtype=float)
    val=lambda name:a[CANDIDATE_NAMES.index(name)]
    for c,off in ((0,-.02),(1,.02)):
        nxt=col(f"next_K_c{c}");free=col(f"free_next_K_c{c}")
        collect.check(close(nxt,col("idle_K")+off+col("gain")*col(f"net_heat_kw_c{c}")),
                      "native _advance heat identity mismatch")
        collect.check(close(free,col("idle_K")+off+col("memory")*(nxt-col("current_K"))),
                      "native _advance free identity mismatch")
        collect.check(close(col(f"net_heat_kw_c{c}"),col("candidate_air")*(col(f"supply_K_c{c}")-nxt)+col(f"reheat_kw_c{c}")),
                      "native forecast net heat mismatch")
        op=val("w_elec0")*sum(val(f"{k}_kw_c{c}") for k in ("fan","chill","pump"))+val("w_gas0")*val(f"heat_kw_c{c}")
        collect.check(close(op,val(f"operating_proxy_c{c}")) and close(op+val(f"comfort_proxy_c{c}"),val(f"step_score_c{c}")),
                      "native first-step proxy mismatch")
    collect.check(row["remaining_steps"]==row["horizon_steps_end"],"causal countdown differs from fixed horizon")

def sensor_audit(row, observations):
    t=row["tick"];lo,hi=row["room_slice"]
    for k,name in ((1,"observed_sensor_next_K"),(2,"observed_sensor_next2_K")):
        v=observations.get(str(t+k))
        expected=None if v is None else v["temperature"][lo:hi]
        collect.check(row[name]==expected,"actual following sensor audit mismatch")

def verify_case(preset, folder, manifest, repo=None, roots=None):
    rec=json.loads((folder/"receipt.json").read_text())
    for k in ("case","scenario","split","dataset","cohort"):
        collect.check(rec[k]==preset[k],"manifest mismatch "+k)
    collect.check(rec["seed"]==int(preset["seed"]) and rec["manifest_sha256"]==sha(manifest)
                  and rec["notebook_sha256"]==collect.V68_SHA256,"manifest/seed/notebook pin mismatch")
    collect.check(datetime.fromisoformat(rec["actual_start"])==datetime.fromisoformat(preset["start"]),"reset mismatch")
    if repo is not None:
        collect.check(rec["source_files_sha256"]==source_record(preset,roots[preset["dataset"]],repo),"source hash mismatch")
    for filename,field in (("factual.jsonl","factual_sha256"),("pairs.jsonl","pairs_sha256"),("native_trace.jsonl","trace_sha256"),
        ("native_exogenous.json","exogenous_sha256"),("native_sensor_observed.json","sensor_observed_sha256"),
        ("paired_trace.json","paired_trace_sha256")):
        collect.check(sha(folder/filename)==rec[field],filename+" hash mismatch")
    facts=read(folder/"factual.jsonl");pairs=read(folder/"pairs.jsonl");trace=read(folder/"native_trace.jsonl")
    exog=json.loads((folder/"native_exogenous.json").read_text())
    sensor=json.loads((folder/"native_sensor_observed.json").read_text())
    traces=json.loads((folder/"paired_trace.json").read_text())
    n=rec["end_tick"]
    collect.check(n==len(trace)==rec["pristine_parent_action_checks"] and rec["factual_rows"]==len(facts)==rec["projection_checks"],"trace/factual count mismatch")
    collect.check(datetime.fromisoformat(trace[-1]["end"]).replace(tzinfo=None)==datetime.fromisoformat(rec["fixed_end_sim_clock"]),"endpoint mismatch")
    by={r["state_id"]:r for r in facts}
    collect.check(len(by)==len(facts) and len({(r["tick"],r["ahu"]) for r in facts})==len(facts),"duplicate factual state/AHU")
    labels=suffix_labels(trace)
    for r in facts:
        t=r["tick"]
        collect.check(r["split"]==preset["split"] and r["case"]==preset["case"] and r["role"]=="native"
                      and r["incumbent_index"]==r["candidate_index"] and r["emitted_action_sha256"]==trace[t]["action"],"factual metadata mismatch")
        verify_forecast(r);check_labels(r,labels(t));sensor_audit(r,sensor)
    state=rec["pair_state"]
    collect.check(len(pairs)==rec["pairs"] and len(pairs)==len(rec["rows"]),"pair count mismatch")
    if state is None:
        collect.check(not traces and not pairs,"unplanned fork traces")
        return facts,pairs,rec
    t=state["tick"]
    base=trace[t:]
    noop=traces["noop"]
    collect.check(noop["trace"]==base and noop["exogenous"]=={k:v for k,v in exog.items() if int(k)>=t},"exact control parity mismatch")
    attempts={v["candidate_index"]:v for v in state["attempts"]}
    collect.check(set(attempts)==set(state["selected_indices"]) and set(traces)=={"noop",*(f"alt-{j}" for j in attempts)},"selected arm mismatch")
    seen={base[0]["action"]}
    retained=[]
    for j in state["selected_indices"]:
        alt=traces[f"alt-{j}"]["trace"]
        collect.check(len(alt)==len(base) and all(x["end"]==y["end"] and x["occ_hash"]==y["occ_hash"] for x,y in zip(base,alt)),
                      "pair occupancy/timestamp mismatch")
        dup=alt[0]["action"] in seen
        collect.check(attempts[j]["first_action_sha256"]==alt[0]["action"] and attempts[j]["status"]==("duplicate_gateway" if dup else "paired"),
                      "pair duplicate/status mismatch")
        if not dup:retained.append(j);seen.add(alt[0]["action"])
    collect.check(retained==[r["candidate_index"] for r in pairs],"retained alternatives differ")
    for row,ev in zip(pairs,rec["rows"]):
        j=row["candidate_index"];inc=row["incumbent"];alt=row["challenger"]
        trial=traces[f"alt-{j}"];traj=trial["trace"]
        collect.check(inc==by[state["state_id"]] and row["state_id"]==state["state_id"]==alt["state_id"]
                      and alt["role"]=="alternative"
                      and alt["emitted_action_sha256"]==traj[0]["action"],"pair feature/metadata join mismatch")
        collect.check(all(inc[k]==alt[k] for k in ("global_features","building_zone_features","remaining_steps","room_slice")),"intervention changed causal context")
        verify_forecast(alt);check_labels(alt,measured_labels(traj,0,len(traj)));sensor_audit(alt,trial["observed"])
        collect.check(row["outcome_receipt"]==ev,"pair receipt mismatch")
        for key,nsteps in (("10",10),("48",48),("end",len(base))):
            if nsteps<=len(base):
                adv, outcome=collect.label(base,traj,nsteps)
                collect.check(adv==row[f"adv_{key}"] and outcome==ev[f"outcome_{key}"],"paired physical/normalized return mismatch")
            else:
                collect.check(row[f"adv_{key}"] is None and ev[f"outcome_{key}"] is None,"truncated horizon mislabeled")
        opening=collect.verified_opening(base)
        expected_safety={k:dict(full=collect.safety_window(path),opening_first_hour=collect.safety_window(path[opening:opening+12]) if opening is not None else None)
                         for k,path in (("incumbent",base),("challenger",traj))}
        collect.check(ev["safety"]==expected_safety,"cold/hot room safety mismatch")
    return facts,pairs,rec

def assemble(panel,out,manifest,split,repo=None,roots=None):
    rows=[r for r in read_manifest(manifest) if r["split"]==split]
    summaries=[];fact_count=pair_count=0
    out.mkdir(parents=True,exist_ok=False)
    # Stream each independently verified case into the canonical corpus.
    # Retain exact JSONL bytes and never load all repeated building contexts
    # from many cases into one Python object graph.
    with (out/"factual.jsonl").open("wb") as fd,(out/"pairs.jsonl").open("wb") as pd:
        for r in rows:
            facts,pairs,rec=verify_case(r,panel/r["case"],manifest,repo,roots)
            fact_count+=len(facts);pair_count+=len(pairs)
            summaries.append(dict(case=r["case"],factual_rows=len(facts),normal_decision_ticks=len({v["tick"] for v in facts}),
                                  pairs=len(pairs),matched_control_ticks=rec["pair_state"]["matched_noop_steps"] if rec["pair_state"] else 0,
                                  pristine_parent_ticks=rec["end_tick"],receipt_sha256=sha(panel/r["case"]/"receipt.json")))
            import shutil
            with (panel/r["case"]/"factual.jsonl").open("rb") as source:shutil.copyfileobj(source,fd)
            with (panel/r["case"]/"pairs.jsonl").open("rb") as source:shutil.copyfileobj(source,pd)
            del facts,pairs,rec
    result=dict(split=split,manifest_sha256=sha(manifest),cases=summaries,factual_rows=fact_count,
                paired_alternatives=pair_count,schema=FEATURE_SCHEMA)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--split",choices=("train","holdout"),required=True)
    a=p.parse_args()
    print(assemble(a.panel,a.out,a.manifest,a.split))
if __name__=="__main__":
    main()
