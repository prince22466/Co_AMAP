"""Audit actual C6 data coverage, observed-sensor alignment, and paired headroom.

Not a model or training selection procedure. Strictly explicit requested split.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import numpy as np
from schema import FOCAL_ZONE_NAMES

MATERIAL = .001
EPS = 1e-12
def read(path):
    with path.open() as f:
        for line in f:yield json.loads(line)

def strict_safety(receipt):
    for window in ("full","opening_first_hour"):
        a=receipt["safety"]["challenger"][window];b=receipt["safety"]["incumbent"][window]
        if a is None or b is None:
            # Unknown next opening is not a verified safety pass.
            return False
        if any(a[k]>b[k]+EPS for k in ("cold_room_steps","hot_room_steps","worst_cold_K","worst_hot_K")):
            return False
    return True

def report(root, split):
    cases=defaultdict(lambda:dict(rows=0,ticks=set(),ahu=set(),regimes=Counter(),room_counts=set(),horizons=Counter(),
                                  next_abs=0.,next_n=0,next2_abs=0.,next2_n=0))
    for row in read(root/"factual.jsonl"):
        if row["split"]!=split or row["role"]!="native":raise ValueError("unexpected label split")
        c=cases[row["case"]];c["rows"]+=1;c["ticks"].add(row["tick"]);c["ahu"].add(row["ahu"])
        c["regimes"][row["load"]]+=1;c["room_counts"].add(row["focal_zone_count"])
        for h in ("10","48","end"):c["horizons"][h]+=row[f"tail_{h}"] is not None
        mat=np.asarray(row["focal_zone_features"],float)
        midpoint=(mat[:,FOCAL_ZONE_NAMES.index("next_K_c0")]+mat[:,FOCAL_ZONE_NAMES.index("next_K_c1")])/2
        for key,prefix in (("observed_sensor_next_K","next"),("observed_sensor_next2_K","next2")):
            if row[key] is not None:
                err=abs(np.asarray(row[key])-midpoint)
                c[prefix+"_abs"]+=float(err.sum());c[prefix+"_n"]+=err.size
    result=dict(split=split,material_fraction=MATERIAL,cases={})
    for name,obj in cases.items():
        result["cases"][name]=dict(rows=obj["rows"],distinct_decision_ticks=len(obj["ticks"]),ahu_count=len(obj["ahu"]),
            regimes=dict(obj["regimes"]),room_counts=sorted(obj["room_counts"]),horizon_labels=dict(obj["horizons"]),
            observed_next_sensor_mae=obj["next_abs"]/obj["next_n"] if obj["next_n"] else None,
            observed_next2_sensor_mae=obj["next2_abs"]/obj["next2_n"] if obj["next2_n"] else None,
            next_sensor_samples=int(obj["next_n"]),next2_sensor_samples=int(obj["next2_n"]))
    result["factual_rows"]=sum(c["rows"] for c in cases.values())
    result["decision_ticks"]=sum(len(c["ticks"]) for c in cases.values())
    result["sensor_audit_only"]=True
    result["aggregate_sensor_mae"]={k:sum(c[k+"_abs"] for c in cases.values())/sum(c[k+"_n"] for c in cases.values())
                                    if sum(c[k+"_n"] for c in cases.values()) else None for k in ("next","next2")}
    pairs=list(read(root/"pairs.jsonl"))
    if any(r["split"]!=split for r in pairs):raise ValueError("unexpected pair split")
    # Aligned candidate-change audit, distinct from latent plant transitions.
    # The V68 sensor timing can hide the first command effect at t+1, so
    # retain t+2 separately; zero-change comparator is explicit.
    aligned={1:[],2:[]}
    for r in pairs:
        inc=r["incumbent"];alt=r["challenger"]
        def first(x):
            mat=np.asarray(x["focal_zone_features"],float)
            return (mat[:,FOCAL_ZONE_NAMES.index("next_K_c0")]+mat[:,FOCAL_ZONE_NAMES.index("next_K_c1")])/2
        pred=first(alt)-first(inc)
        for k,field in ((1,"observed_sensor_next_K"),(2,"observed_sensor_next2_K")):
            if inc[field] is None or alt[field] is None:continue
            actual=np.asarray(alt[field])-np.asarray(inc[field])
            aligned[k].append(dict(state_id=r["state_id"],candidate_index=r["candidate_index"],
                                   predicted_delta_K=pred.tolist(),observed_sensor_delta_K=actual.tolist(),
                                   mean_abs_error_K=float(np.mean(abs(pred-actual))),
                                   zero_delta_error_K=float(np.mean(abs(actual)))))
    result["paired_sensor_delta_audit"]={}
    for k,items in aligned.items():
        p=np.array([v for x in items for v in x["predicted_delta_K"]]);y=np.array([v for x in items for v in x["observed_sensor_delta_K"]])
        result["paired_sensor_delta_audit"][str(k)]=dict(samples=len(p),paired_candidates=len(items),
            forecast_delta_MAE_K=float(np.mean(abs(p-y))) if len(p) else None,
            zero_delta_MAE_K=float(np.mean(abs(y))) if len(y) else None,rows=items,
            caution="actual gateway sensor contrast, not an observed latent plant afterstate")
    result["pairs"]=len(pairs);result["pair_states"]=len({r["state_id"] for r in pairs});result["horizons"]={}
    for h in ("10","48","end"):
        evaluated=[r for r in pairs if r[f"adv_{h}"] is not None]
        lower=[];joint=[];material=[];safe=[]
        rows=[]
        for r in evaluated:
            y=np.asarray(r[f"adv_{h}"])
            is_joint=bool(y[0]<-EPS and y[1]<-EPS and y[2]<=EPS)
            is_material=bool(is_joint and y.sum()<=-MATERIAL)
            s_ok=strict_safety(r["outcome_receipt"]) if h=="end" else None
            if y.sum()<-EPS:lower.append(r)
            if is_joint:joint.append(r)
            if is_material:material.append(r)
            if is_material and s_ok:safe.append(r)
            v=r["outcome_receipt"][f"outcome_{h}"]
            rows.append(dict(case=r["case"],layout=r["layout"],state=r["state_id"],candidate_index=r["candidate_index"],
                             template=r["challenger"]["candidate_template"],normalized_ECD=y.tolist(),
                             actual_weighted_ECD_delta=v["delta"][:3],actual_raw_kwh_delta=sum(v["delta"][3:5]),
                             joint=is_joint,material_joint=is_material,strict_full_and_opening_safety=s_ok))
        result["horizons"][h]=dict(eligible=len(evaluated),lower_total=len(lower),joint_signs=len(joint),
            material_joint=len(material),material_states=len({r["state_id"] for r in material}),
            material_layouts=sorted({r["layout"] for r in material}),strict_material_joint=len(safe) if h=="end" else None,rows=rows)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--split",choices=("train","holdout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=report(a.data,a.split);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("cases","horizons")},indent=2))
if __name__=="__main__":main()
