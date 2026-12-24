"""Independent C7 macro evidence verification, including exact zero trace."""
import argparse,json
from pathlib import Path
import numpy as np
from collect_window import (HERE,read_manifest,read_plan,interval,sha,macro_label,action_sequence_digest,WINDOW_STEPS,C6_MODEL_SHA)
from score_policy import get_native
import collect

def readrows(path):return [json.loads(l) for l in path.read_text().splitlines() if l]

def verify(folder,manifest,axes,phase,policy=None,census_root=None):
    rec=json.loads((folder/"receipt.json").read_text())
    r=next(v for v in read_manifest(manifest) if v["case"]==rec["case"])
    t,end,fixed=interval(r)
    collect.check(rec["phase"]==phase and r["phase"]==("gradient" if phase=="census" else phase)
                  and rec["split"]==r["split"] and rec["scenario"]==r["scenario"] and rec["seed"]==int(r["seed"])
                  and rec["manifest_sha256"]==sha(manifest) and rec["axes_sha256"]==sha(axes)
                  and rec["c6_model_sha256"]==C6_MODEL_SHA and rec["notebook_sha256"]==collect.V68_SHA256,
                  "macro manifest/source/axes pin mismatch")
    collect.check(rec["window_start_tick"]==t and rec["window_steps"]==WINDOW_STEPS and rec["full_end_tick"]==end
                  and rec["fixed_end_sim_clock"]==fixed.isoformat(),"macro window endpoint mismatch")
    for filename,field in (("native_trace.jsonl","native_trace_sha256"),("native_exogenous.json","native_exogenous_sha256"),
                           ("native_hook_log.jsonl","native_hook_log_sha256"),("menu_census.jsonl","menu_census_sha256")):
        collect.check(rec[field]==sha(folder/filename),"macro native evidence digest mismatch")
    native=readrows(folder/"native_trace.jsonl");exog=json.loads((folder/"native_exogenous.json").read_text())
    menus=readrows(folder/"menu_census.jsonl");log=readrows(folder/"native_hook_log.jsonl")
    collect.check(len(native)==rec["pristine_parent_ticks"]==rec["end_tick"]==(t+WINDOW_STEPS if phase=="census" else end),"native trace count mismatch")
    collect.check(len(log)==rec["native_projection_checks"] and all(not x["changed"] and x["native"]==x["selected"]
                    and t<=x["tick"]<t+WINDOW_STEPS for x in log),"native chosen command parity mismatch")
    allow={"split","case","tick","ahu","candidate_indices","costs","phi","native_index","command_aliases","min_gain_frac"}
    for m in menus:
        ids=m["candidate_indices"];cost=m["costs"]
        collect.check(set(m)==allow and m["split"]=="train" and m["case"]==r["case"] and t<=m["tick"]<t+WINDOW_STEPS,
                      "unlabelled census feature schema changed")
        phi=np.asarray(m["phi"],float)
        collect.check(get_native(ids,cost,m["min_gain_frac"])==m["native_index"] and len(m["command_aliases"])==len(ids)
                      and phi.shape==(len(ids),2) and np.isfinite(phi).all(),"native census choice/projection mismatch")
    collect.check(len({(m["tick"],m["ahu"]) for m in menus})==len(menus),"duplicate census menu")
    if phase=="census":
        collect.check(not rec["rows"] and rec["zero_nochange_ticks"]==0 and rec["macro_trace_sha256"] is None
                      and rec["policy_set_sha256"] is None and not (folder/"macro_trace.json").exists(),
                      "census unexpectedly ran a policy arm")
        return rec
    p=read_plan(policy,phase,axes,manifest)
    collect.check(rec["policy_set_sha256"]==sha(policy) and rec["macro_trace_sha256"]==sha(folder/"macro_trace.json"),"policy/trace pin mismatch")
    if phase=="gradient":
        census=census_root/r["case"]
        c=verify(census,manifest,axes,"census")
        prefix=readrows(census/"native_trace.jsonl")
        collect.check(rec["census_receipt_sha256"]==sha(census/"receipt.json") and native[:len(prefix)]==prefix
                      and menus==readrows(census/"menu_census.jsonl"),"gradient parent does not replay census")
    traces=json.loads((folder/"macro_trace.json").read_text())
    base=native[t:];parent_exog={k:v for k,v in exog.items() if int(k)>=t}
    rows=rec["rows"]
    collect.check(rows==readrows(folder/"pairs.jsonl"),"macro case row receipt differs")
    plan={v["proposal_id"]:v for v in p["cases"][r["case"]]}
    collect.check(set(traces)==set(plan)=={v["proposal_id"] for v in rows} and len(rows)==len(plan),"missing macro arm")
    opening=collect.verified_opening(base)
    for row in rows:
        key=row["proposal_id"];proposal=plan[key];arm=traces[key];alt=arm["trace"]
        collect.check(row["theta"]==proposal["theta"] and row["menu_radius"]==proposal["menu_radius"],"macro coefficients changed")
        collect.check(len(base)==len(alt) and all(a["end"]==b["end"] and a["occ_hash"]==b["occ_hash"] for a,b in zip(base,alt)),
                    "matched macro occupancy/timestamp failed")
        common=set(arm["exogenous"])&set(parent_exog)
        collect.check(all(arm["exogenous"][k]==parent_exog[k] for k in common),"matched macro weather/sensor failed")
        diag=arm["hook_log"];switch=[v for v in diag if v["changed"]]
        collect.check(all(t<=v["tick"]<t+WINDOW_STEPS and v["changed"]==(v["native"]!=v["selected"]) for v in diag)
                      and len({(v["tick"],v["ahu"]) for v in diag})==len(diag)
                      and len(diag)==row["eligible_hooks"]==row["projection_checks"]==arm["projection_checks"],
                      "macro direct decision log mismatch")
        for z in diag:
            if "ids" in z:
                collect.check(z["native"] in z["ids"] and z["selected"] in z["ids"],"correction selected illegal native candidate")
            elif z["changed"]:
                raise ValueError("unverified changed native candidate")
        diff=[a["action"]!=b["action"] for a,b in zip(base,alt)]
        collect.check(row["hook_switches"]==len(switch) and row["active_ticks_with_switch"]==len({v["tick"] for v in switch})
                      and row["emitted_diff_window"]==sum(diff[:WINDOW_STEPS])
                      and row["emitted_diff_after_window"]==sum(diff[WINDOW_STEPS:])
                      and row["window_actions_sha256"]==action_sequence_digest(alt[:WINDOW_STEPS])
                      and row["native_window_actions_sha256"]==action_sequence_digest(base[:WINDOW_STEPS]),
                      "macro emitted action divergence mismatch")
        for h,n in (("window",WINDOW_STEPS),("48",48),("end",len(base))):
            collect.check(row[f"outcome_{h}"]==macro_label(base,alt,n),"raw macro loss/physical meter mismatch")
        safe={k:dict(full=collect.safety_window(trace),opening_first_hour=collect.safety_window(trace[opening:opening+12]) if opening is not None else None)
              for k,trace in (("incumbent",base),("challenger",alt))}
        collect.check(row["opening_tick"]==opening and row["safety"]==safe,"macro occupied room/opening mismatch")
        if not any(proposal["theta"]):
            collect.check(alt==base and arm["exogenous"]==parent_exog and not switch and rec["zero_nochange_ticks"]==len(base),"exact zero full-path parity failed")
    return rec

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir",type=Path,required=True);p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--axes",type=Path,required=True);p.add_argument("--phase",choices=("census","gradient","line","blind"),required=True)
    p.add_argument("--policy",type=Path);p.add_argument("--census-root",type=Path)
    a=p.parse_args()
    r=verify(a.case_dir,a.manifest,a.axes,a.phase,a.policy,a.census_root)
    print("verified",r["phase"],r["case"],len(r["rows"]),"zero ticks",r["zero_nochange_ticks"])
if __name__=="__main__":main()
