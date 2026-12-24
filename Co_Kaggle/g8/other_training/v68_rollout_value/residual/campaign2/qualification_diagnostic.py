"""Research-only qualification rank; freeze cutoff from crossed OOF before test."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from train_listwise import (HERE,read,validate,validate_rows,crossed_folds,oof_numeric,
    oof_probability,canonical_hash,state_stats,pick,actual_material,predict_qualifier,in_support)


def freeze(data,frozen,out):
    dev=read(data)
    validate_rows(dev)
    model_path=Path(frozen)/"model.json"
    m=json.loads(model_path.read_text())
    if any(r["split"]!="train" for r in dev) or canonical_hash(dev)!=m["train_sha256"]:
        raise ValueError("diagnostic requires exact frozen development data only")
    folds=crossed_folds(dev);n=m["numeric"]
    _,support=oof_numeric(dev,folds,n["alpha"],n["contrast"],n["use_residual"],True)
    p=oof_probability(dev,folds,m["qualifier"]["alpha"])
    y=np.array([r["adv_10"] for r in dev])
    candidates=[]
    for threshold in sorted(set([0.,1.,*p.tolist()])):
        chosen=pick(dev,-p,support&(p>threshold))
        stats=state_stats(dev,y,chosen)
        candidates.append({"threshold":float(threshold),"stats":stats})
    valid=[r for r in candidates if r["stats"]["nonqualifying_switches"]==0 and
           len(r["stats"]["joint_improvement_layouts"])>=2 and r["stats"]["material_joint_wins"]>0]
    best=max(valid,key=lambda r:(r["stats"]["mean_compliant_saving"],r["threshold"])) if valid else None
    d={"train_sha256":m["train_sha256"],
       "frozen_model_sha256":hashlib.sha256(model_path.read_bytes()).hexdigest(),
       "cutoff":best["threshold"] if best else 1.,
       "status":"research cutoff selected on crossed OOF only" if best else "abstain: no compliant two-layout OOF cutoff",
       "oof_supported_pairs":int(support.sum()),"oof_candidates":candidates,
       "selected_oof":best if best else candidates[-1],
       "oof_top_probability_without_cutoff":state_stats(dev,y,pick(dev,-p,np.ones(len(dev),bool)))}
    Path(out).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    return d


def evaluate(data,frozen,diagnostic,out):
    rows=read(data);dev,hold=validate(rows)
    model_path=Path(frozen)/"model.json";m=json.loads(model_path.read_text())
    d=json.loads(Path(diagnostic).read_text())
    if canonical_hash(dev)!=d["train_sha256"] or m["train_sha256"]!=d["train_sha256"] or (
        hashlib.sha256(model_path.read_bytes()).hexdigest()!=d["frozen_model_sha256"]):
        raise ValueError("frozen main model/diagnostic provenance mismatch")
    y=np.array([r["adv_10"] for r in hold]);raw=np.array([r["score_challenger"]-r["score_incumbent"] for r in hold])
    p=predict_qualifier(m["qualifier"],hold)
    g=m["guard"];support=in_support(hold,m["numeric"],g["bank"],g["support_radius"])
    chosen={"emitted_v68":np.zeros(len(hold),bool),"raw_original_rank":pick(hold,raw,raw<0.),
            "top_probability_no_cutoff":pick(hold,-p,np.ones(len(hold),bool)),
            "learned_probability_cutoff":pick(hold,-p,support&(p>d["cutoff"])),
            "material_joint_oracle":pick(hold,y.sum(axis=1),actual_material(y))}
    report={"scope":"separate research-only joint qualification ranking, numeric safety guard unchanged",
            "cutoff":d["cutoff"],"oof_status":d["status"],"selected_oof":d["selected_oof"],
            "supported_pairs":int(support.sum()),"choices":{k:state_stats(hold,y,v) for k,v in chosen.items()},
            "promotion":"not accepted: diagnostic only"}
    Path(out).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--frozen",type=Path,default=HERE/"results")
    p.add_argument("--diagnostic",type=Path,default=HERE/"results/qualification_freeze.json")
    p.add_argument("--out",type=Path,default=HERE/"results/qualification_report.json")
    p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    if a.freeze_only:
        r=freeze(a.data,a.frozen,a.diagnostic)
        print(r["status"],r["cutoff"],r["selected_oof"]["stats"])
    else:
        r=evaluate(a.data,a.frozen,a.diagnostic,a.out)
        print(r["choices"])
