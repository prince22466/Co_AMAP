"""Audit raw electric/gas and room-step outcomes of frozen reported choices."""
import argparse
import json
from pathlib import Path
import numpy as np
from train_qualifier import HERE,prepare_rows,state_groups,macro


def run(prior,new,receipts,reports,out):
    _,hold=prepare_rows(prior,new)
    index={}
    for c in sorted({r["case"] for r in hold}):
        receipt=json.loads((receipts/(c+".json")).read_text())
        for item in receipt["rows"]:
            k=(item["state_id"],item["candidate_id"])
            if k in index or item["components"]!=["energy","carbon","comfort","electric_kwh","gas_kwh","cold","hot"]:
                raise ValueError("invalid physical receipt schema")
            index[k]=item["outcome_10"]
    keys=[(r["state_id"],r["candidate_id"]) for r in hold]
    if set(keys)!=set(index):raise ValueError("physical receipt/data mismatch")
    for r,key in zip(hold,keys):
        v=index[key]
        np.testing.assert_allclose(np.array(v["delta"][:3])/v["relative_to_incumbent_total"],r["adv_10"],rtol=1e-10,atol=1e-12)
    states=state_groups(hold);state_reps=[hold[g[0]] for g in states]
    base=np.array([index[keys[g[0]]]["incumbent"][3:] for g in states])
    for g,b in zip(states,base):
        if any(not np.array_equal(index[keys[i]]["incumbent"][3:],b) for i in g):
            raise ValueError("shared-state raw baseline differs")
    baseline=macro(state_reps,base)
    result={"scope":"equal-case/state mean absolute modeled outcomes over matched 50-minute windows; not episode sums",
            "components":["electric_kwh","gas_kwh","cold_occupied_room_steps","hot_occupied_room_steps"],
            "baseline_mean":baseline.tolist(),"models":{}}
    for name,file in reports.items():
        doc=json.loads(file.read_text())
        details={(r["state_id"],r["candidate_id"]):r["proposed"] for r in doc["heldout"]["details"]}
        if set(details)!=set(keys):raise ValueError("reported candidates do not match physical receipts")
        strategies=next(iter(details.values())).keys()
        metrics={}
        for strategy in strategies:
            dd=[]
            for g in states:
                selected=[i for i in g if details[keys[i]][strategy]]
                if len(selected)>1:raise ValueError("reported multiple emitted choices")
                dd.append(index[keys[selected[0]]]["delta"][3:] if selected else [0.]*4)
            mean=macro(state_reps,np.array(dd))
            metrics[strategy]={"mean_delta":mean.tolist(),
                               "mean_absolute":(baseline+mean).tolist(),
                               "mean_total_energy_kwh_delta":float(mean[:2].sum()),
                               "relative_total_energy_change":float(mean[:2].sum()/max(1e-12,baseline[:2].sum()))}
        result["models"][name]=metrics
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,default=HERE.parent/"campaign3/data/pairs.jsonl")
    p.add_argument("--data",type=Path,default=HERE/"data/pairs.jsonl")
    p.add_argument("--receipts",type=Path,default=HERE/"data/receipts")
    p.add_argument("--main",type=Path,default=HERE/"results/report.json")
    p.add_argument("--multitask",type=Path,default=HERE/"results_multitask/report.json")
    p.add_argument("--out",type=Path,default=HERE/"physical_audit.json")
    a=p.parse_args()
    r=run(a.prior,a.data,a.receipts,{"main":a.main,"multitask":a.multitask},a.out)
    print("baseline",r["baseline_mean"])
    for k,v in r["models"].items():print(k,"oracle",v["material_joint_oracle"],"guard",v["learned_conservative_guard"])
