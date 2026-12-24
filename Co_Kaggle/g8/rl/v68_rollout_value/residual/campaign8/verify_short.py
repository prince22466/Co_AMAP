"""Independent C8 verification: frozen sample plan, full 10-step evidence."""
import argparse,json
from pathlib import Path
import numpy as np
from collect_short import HERE,HORIZON,readrows,sample_plan,short_labels,short_outcome
from provenance import read_manifest,sha
from assemble_dense import verify_forecast
from dense_value import encode,OBSD
from feature_archive import feature_names
import collect

def verify_common(rec,r,manifest,phase):
    pin=json.loads((HERE/"source_hashes.json").read_text())
    for k in ("case","scenario","split","dataset","cohort"):
        collect.check(rec[k]==r[k],"C8 receipt identity changed")
    collect.check(rec["phase"]==phase and rec["seed"]==int(r["seed"]) and rec["manifest_sha256"]==sha(manifest)
                  and rec["source_hashes_sha256"]==sha(HERE/"source_hashes.json")
                  and rec["source_files"]==pin["cases"][r["case"]]
                  and rec["notebook_sha256"]==collect.V68_SHA256
                  and rec["feature_names"]==feature_names(),"C8 source/notebook/feature pin mismatch")

def check_raw(folder,rec,names):
    for name,key in names:
        collect.check(sha(folder/name)==rec[key],"C8 artifact digest mismatch "+name)

def verify_census(folder,r,manifest):
    rec=json.loads((folder/"receipt.json").read_text());verify_common(rec,r,manifest,"census")
    check_raw(folder,rec,(("native_trace.jsonl","native_trace_sha256"),("native_exogenous.json","native_exogenous_sha256"),
        ("menu_census.jsonl","menu_census_sha256"),("sample_plan.json","sample_plan_sha256")))
    trace=readrows(folder/"native_trace.jsonl");menus=readrows(folder/"menu_census.jsonl")
    plan=json.loads((folder/"sample_plan.json").read_text())
    collect.check(rec["pristine_parent_action_checks"]==rec["end_tick"]==len(trace)==int(r["probe_steps"])
                  and not rec["rows"] and rec["pairs"]==0 and rec["projection_checks"]==0,"census was not passive")
    collect.check(all("extreme_K" in v for v in trace),"missing full building room audit in census")
    collect.check(plan==sample_plan(menus,r) and rec["strata"]==plan["strata"],"pre-label sampling plan mismatch")
    collect.check(len(menus)==rec["eligible_menus"] and len({m["tick"] for m in menus})==rec["eligible_ticks"],"eligible census count mismatch")
    allow={"state_id","tick","ahu","load","incumbent_index","incumbent","native_score","raw_argmin_index",
           "native_menu_indices","native_menu_scores","native_menu_templates","finite_distinct_candidate_indices"}
    for m in menus:
        ids=m["native_menu_indices"];cost=m["native_menu_scores"]
        collect.check(set(m)==allow and m["state_id"]==f"{r['case']}:{m['tick']}:{m['ahu']}"
            and int(r["warm"])<=m["tick"]<int(r["probe_steps"])
            and len(ids)>0 and len(ids)==len(cost)==len(m["native_menu_templates"])
            and all(np.isfinite(cost)) and np.isfinite(m["native_score"]) and ids==[j for _,j in sorted(zip(cost,ids))]
            and len(set(ids))==len(ids) and m["incumbent_index"] not in ids
            and set(ids).issubset(m["finite_distinct_candidate_indices"]),"invalid legal native menu census")
    return rec

def verify_row_feature(row):
    # C6 verifies native first-step forecast equations and causal countdown;
    # C8's measured fixed-end label is intentionally unavailable, so pass
    # only a copied structural countdown to that validator, then assert nulls.
    verify_forecast(dict(row,horizon_steps_end=row["remaining_steps"]))
    collect.check(row["tail_48"] is None and row["total_48"] is None and row["horizon_steps_48"] is None
        and row["tail_end"] is None and row["total_end"] is None and row["horizon_steps_end"] is None,
        "C8 fabricated longer measured horizon")

def verify_replay(folder,census,r,manifest):
    old=verify_census(census,r,manifest)
    rec=json.loads((folder/"receipt.json").read_text());verify_common(rec,r,manifest,"replay")
    collect.check(rec["census_receipt_sha256"]==sha(census/"receipt.json") and rec["sample_plan_sha256"]==old["sample_plan_sha256"],
                  "pre-outcome plan pin mismatch")
    check_raw(folder,rec,(("native_trace.jsonl","native_trace_sha256"),("native_exogenous.json","native_exogenous_sha256"),
        ("menu_replay.jsonl","menu_replay_sha256"),("paired_trace.json","paired_trace_sha256"),("pairs.jsonl","pairs_sha256")))
    trace=readrows(folder/"native_trace.jsonl");menus=readrows(folder/"menu_replay.jsonl")
    exog=json.loads((folder/"native_exogenous.json").read_text())
    raw=json.loads((folder/"paired_trace.json").read_text())
    pairs=readrows(folder/"pairs.jsonl")
    plan=json.loads((census/"sample_plan.json").read_text())
    selected=[v for v in plan["strata"] if v["state"] is not None]
    collect.check(rec["strata"]==plan["strata"] and len(rec["states"])==rec["projection_checks"]==len(selected)
        and len(trace)==rec["pristine_parent_action_checks"]==rec["end_tick"]==int(r["probe_steps"])+HORIZON-1
        and rec["exact_census_prefix_ticks"]==int(r["probe_steps"])
        and trace[:int(r["probe_steps"])]==readrows(census/"native_trace.jsonl") and menus==readrows(census/"menu_census.jsonl"),
        "exact full census prefix/replay mismatch")
    collect.check(all("extreme_K" in v for v in trace),"missing full native room audit")
    rows_by={(z["state_id"],z["candidate_index"]):z for z in pairs}
    collect.check(len(rows_by)==len(pairs)==rec["pairs"]==len(rec["rows"]),"pair row count mismatch")
    evid={(z["state_id"],z["candidate_id"]):z for z in rec["rows"]}
    actual_alt=duplicates=attempts=0
    collect.check(set(raw)=={v["state"]["state_id"] for v in selected},"unplanned/missing paired trace")
    for p,s in zip(selected,rec["states"]):
        collect.check(all(s[k]==v for k,v in p.items()),"sampled state receipt changed")
        state=p["state"];sid=state["state_id"];t=state["tick"];base=trace[t:t+HORIZON]
        arms=raw[sid];no=arms["noop"]
        bex={k:v for k,v in exog.items() if t<=int(k)<t+HORIZON}
        collect.check(len(base)==HORIZON and no["trace"]==base and no["exogenous"]==bex and no["projection_checks"]==1
           and s["matched_noop_steps"]==HORIZON and s["parent_first_action_sha256"]==base[0]["action"],"short no-change fork parity failed")
        collect.check(set(arms)=={"noop",*(f"alt-{v['candidate_id']}" for v in p["selection"])}
             and len(s["attempts"])==len(p["selection"]),"unplanned/missing short candidate arm")
        seen={base[0]["action"]};retained=0
        for selection,tryrow in zip(p["selection"],s["attempts"]):
            j=selection["candidate_id"];attempts+=1;arm=arms[f"alt-{j}"];alt=arm["trace"]
            collect.check(arm["projection_checks"]==1 and len(alt)==HORIZON and all("extreme_K" in v for v in alt)
                 and all(a["end"]==b["end"] and a["occ_hash"]==b["occ_hash"] for a,b in zip(base,alt)),
                 "matched short actual occupancy/time/full-room audit mismatch")
            common=set(arm["exogenous"])&set(bex)
            collect.check(all(arm["exogenous"][k]==bex[k] for k in common),"matched short weather/schedule sensor mismatch")
            collect.check(tryrow["candidate_id"]==j and tryrow["source"]==selection["source"] and tryrow["p_candidate"]==selection["p_candidate"]
                 and tryrow["first_action_sha256"]==alt[0]["action"] and tryrow["compared_exogenous_ticks"]==len(common)
                 and tryrow["missing_exogenous_ticks"]==len(set(arm["exogenous"])^set(bex)),"short sampling/attempt receipt mismatch")
            duplicate=alt[0]["action"] in seen
            if duplicate:
                expected="same_gateway_as_incumbent" if alt[0]["action"]==base[0]["action"] else "duplicate_gateway"
                collect.check(tryrow["status"]==expected and (sid,j) not in rows_by,"gateway duplicate retained as label")
                duplicates+=1;continue
            seen.add(alt[0]["action"]);retained+=1;actual_alt+=1
            collect.check(tryrow["status"]=="paired" and (sid,j) in rows_by,"real alternative omitted")
            row=rows_by[sid,j];a,b=row["incumbent"],row["challenger"]
            collect.check(row["split"]==r["split"]==a["split"]==b["split"] and row["case"]==r["case"]
             and row["stratum"]==p["stratum"] and row["p_state"]==p["p_state"] and row["p_candidate"]==selection["p_candidate"]
             and row["selection_source"]==selection["source"] and a["role"]=="native" and b["role"]=="alternative"
             and a["state_id"]==b["state_id"]==sid and a["candidate_index"]==b["incumbent_index"]==state["incumbent_index"]
             and b["candidate_index"]==j and a["native_score"]==state["native_score"]
             and b["native_score"]==state["native_menu_scores"][state["native_menu_indices"].index(j)],"short causal state/score metadata mismatch")
            for row_i,path,field in ((a,base,"incumbent_X"),(b,alt,"challenger_X")):
                verify_row_feature(row_i)
                collect.check(row_i["remaining_steps"]==rec["full_end_tick"]-t and row_i["emitted_action_sha256"]==path[0]["action"]
                     and row_i["observation_after_sha256"]==path[0]["obs"],"short causal countdown/gateway mismatch")
                expected=short_labels(path)
                collect.check(all(row_i[k]==v for k,v in expected.items()),"short actual labels mismatch")
                vector=encode(row_i)
                stored=np.asarray(row[field],dtype=np.float64)
                collect.check(vector.shape==stored.shape==(243,) and vector.tobytes()==stored.tobytes(),"exact C6 feature vector mismatch")
            collect.check(np.array_equal(encode(a)[:OBSD],encode(b)[:OBSD]),"paired causal common state changed")
            adv,outcome=short_outcome(base,alt);ev=row["outcome_receipt"]
            collect.check(adv==row["adv_10"] and outcome==ev["outcome_10"] and ev==evid[sid,j]
                 and ev["matched_noop_steps"]==HORIZON and ev["next_opening"] is None,"short actual reward/physical meter outcome mismatch")
            safety={k:dict(full=collect.safety_window(v),opening_first_hour=None) for k,v in (("incumbent",base),("challenger",alt))}
            collect.check(ev["safety"]==safety,"short worst occupied room safety mismatch")
        collect.check(retained==s["retained_alternatives"],"state retained count mismatch")
    collect.check(attempts==rec["selected"] and duplicates==rec["emitted_noops"] and actual_alt==rec["pairs"],"attempt/retained counts mismatch")
    return rec,pairs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--phase",choices=("census","replay"),required=True)
    p.add_argument("--case-dir",type=Path,required=True);p.add_argument("--census",type=Path)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    a=p.parse_args()
    receipt=json.loads((a.case_dir/"receipt.json").read_text())
    r=next(v for v in read_manifest(a.manifest) if v["case"]==receipt["case"])
    if a.phase=="census":rec=verify_census(a.case_dir,r,a.manifest)
    else:rec,_=verify_replay(a.case_dir,a.census,r,a.manifest)
    print("verified",a.phase,r["case"],rec["pairs"],"actual alternatives")
if __name__=="__main__":main()
