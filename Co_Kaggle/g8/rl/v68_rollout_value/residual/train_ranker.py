"""Cost-sensitive logistic action ranker; probability is not a cost prediction."""
import argparse
import json
from pathlib import Path
import numpy as np
from train_residual import (HERE,PROJECT,EPS,ALPHAS,weights,macro,groups,score_delta,
    design,join,read,split_validate,metrics,canonical_hash,gate_vote,predict,weather_city)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-x))


def solve_logistic(z, y, w, offset, alpha, nonnegative=False):
    """Convex regularized binary NLL with exact damped Newton steps."""
    beta=np.zeros(z.shape[1])
    if alpha is None or not np.any(w):
        return beta
    def objective(b):
        a=offset+z@b
        return float(np.sum(w*(np.logaddexp(0.,a)-y*a))+.5*alpha*(b@b))
    for _ in range(60):
        prob=sigmoid(offset+z@beta)
        grad=z.T@(w*(prob-y))+alpha*beta
        hessian=z.T@((w*prob*(1-prob))[:,None]*z)+alpha*np.eye(z.shape[1])
        step=np.linalg.solve(hessian,grad)
        old=objective(beta)
        rate=1.
        for _ in range(30):
            candidate=beta-rate*step
            if nonnegative:
                candidate=np.maximum(0.,candidate)
            if objective(candidate)<=old+EPS:
                break
            rate*=.5
        if np.max(abs(candidate-beta)) < 1e-10:
            beta=candidate; break
        beta=candidate
    return beta


def fit(rows,h,rich,alpha):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("ranker fit requires training rows")
    y=np.array([sum(r[f"adv_{h}"]) for r in rows])
    labels=(y < -EPS).astype(float)
    base=weights(rows)
    w=base*abs(y)
    if w.sum()>0:
        w=w*len(rows)/w.sum()
    d=np.array([score_delta(r) for r in rows])
    native_scale=max(EPS,float(np.sqrt(np.average(d*d,weights=base))))
    native=-d/native_scale
    # Positive coefficient preserves original native ordering; zero is a tie.
    prior=float(solve_logistic(native[:,None],labels,w,np.zeros(len(rows)),1.,True)[0])
    offset=prior*native
    x=np.stack([design(r,rich) for r in rows])
    mu=np.average(x,axis=0,weights=base)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=base))
    sd[sd<EPS]=1.
    z=np.column_stack((np.ones(len(rows)),(x-mu)/sd))
    beta=solve_logistic(z,labels,w,offset,alpha)
    return {"rich":rich,"alpha":alpha,"native_scale":native_scale,"prior_coefficient":prior,
            "mean":mu.tolist(),"scale":sd.tolist(),"residual_coef":beta.tolist()}


def probabilities(model,rows):
    x=np.stack([design(r,model["rich"]) for r in rows])
    z=np.column_stack((np.ones(len(rows)),(x-model["mean"])/model["scale"]))
    prior=-np.array([score_delta(r) for r in rows])/model["native_scale"]*model["prior_coefficient"]
    return sigmoid(prior),sigmoid(prior+z@np.array(model["residual_coef"]))


def select(rows,h,rich):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("ranker selection requires development rows")
    folds=groups(rows)
    if len(folds)<2:
        return None,.5,{"folds":folds,"status":"one group: prior-only"}
    total=np.array([sum(r[f"adv_{h}"]) for r in rows])
    candidates=[]
    for a in ALPHAS:
        probs=np.empty(len(rows))
        for group in folds:
            train=[r for r in rows if r["case"] not in group]
            ix=[i for i,r in enumerate(rows) if r["case"] in group]
            m=fit(train,h,rich,a)
            probs[ix]=probabilities(m,[rows[i] for i in ix])[1]
        thresholds=sorted(set([.5,1.,*probs.tolist()]))
        for threshold in thresholds:
            chosen=probs>threshold
            regret=macro(rows,np.where(chosen,total,0.)-np.minimum(0.,total))
            candidates.append({"alpha":a,"threshold":float(threshold),"oof_regret":float(regret),
                               "oof_switches":int(chosen.sum())})
    best=min(candidates,key=lambda c:(round(c["oof_regret"],12),-c["threshold"],
                  -float("inf") if c["alpha"] is None else -c["alpha"]))
    return best["alpha"],best["threshold"],{"folds":folds,"selected":best,"candidates":candidates}


def evaluate(model,rows,h,guard_model,dev_layouts=()):
    y=np.array([r[f"adv_{h}"] for r in rows]); total=y.sum(axis=1)
    raw=np.array([score_delta(r) for r in rows])
    prior,prob=probabilities(model,rows)
    rank=prob>model["threshold"]
    _,cost,risk=predict(guard_model,rows)
    support,gated=gate_vote(guard_model,rows,cost,risk)
    options={"emitted_v68":np.zeros(len(rows),bool),"raw_original_rank":raw<0.,"logistic_prior_rank":prior>.5,
             "learned_probability_rank":rank,"rank_intersect_existing_guard":rank&gated,
             "unconstrained_oracle":total<-EPS}
    choices={k:metrics(rows,y,v) for k,v in options.items()}
    truth=(total<-EPS).astype(float)
    winning_layouts=[]
    for layout in sorted({r["layout"] for r in rows}-set(dev_layouts)):
        ix=np.array([r["layout"]==layout for r in rows])
        delta=total*(rank.astype(float)-(raw<0.).astype(float))
        if float(macro([r for r,s in zip(rows,ix) if s],delta[ix])) < -EPS:
            winning_layouts.append(layout)
    learned=choices["learned_probability_rank"]
    checks={"rank_beats_raw_original_regret":learned["mean_pair_oracle_regret"] < choices["raw_original_rank"]["mean_pair_oracle_regret"]-EPS,
            "rank_beats_logistic_prior_regret":learned["mean_pair_oracle_regret"] < choices["logistic_prior_rank"]["mean_pair_oracle_regret"]-EPS,
            "rank_beats_emitted_v68_regret":learned["mean_pair_oracle_regret"] < choices["emitted_v68"]["mean_pair_oracle_regret"]-EPS,
            "rank_benefits_two_unseen_layouts":len(winning_layouts)>=2}
    guard=choices["rank_intersect_existing_guard"]
    return {"n":len(rows),"choices":choices,"existing_guard_support":int(support.sum()),
            "unseen_layouts_with_rank_gain":winning_layouts,"rank_transfer_checks":checks,
            "rank_transfer_pass":all(checks.values()),
            "joint_guard_pass":bool(guard["switches"]>0 and guard["material_joint_wins"]==guard["switches"]),
            "brier_probability_score_descriptive":float(macro(rows,(prob-truth)**2)),
            "pair_predictions":[{"case":r["case"],"tick":r["tick"],"layout":r["layout"],
                    "load":r["load"],"probability":float(p),"prior_probability":float(q),
                    "measured_total":float(t),"chosen":bool(c)} for r,p,q,t,c in zip(rows,prob,prior,total,rank)]}


def run(panel,data,scores,out):
    rows=read(data)
    if panel=="fresh":
        horizons=(10,); rich=True; known=("rk2",)
    else:
        rows=join(rows,read(scores),panel); rich=False
        horizons=(10,48) if panel=="archive" else (10,48,"opening")
        known=() if panel=="archive" else ("ks1",)
    dev,hold=split_validate(rows,panel,horizons,known,rich)
    guard=json.loads((HERE/"results"/panel/"model.json").read_text())
    if guard["training_sha256"]!=canonical_hash(dev):
        raise ValueError("ranker and numerical guard train data disagree")
    model={"panel":panel,"training_sha256":canonical_hash(dev),"heads":{}}
    report={"panel":panel,"train_pairs":len(dev),"heldout_pairs":len(hold),"train_groups":groups(dev),
            "promotion":"not accepted","probability_not_cost":True,
            "evidence":"same inspected panel as numerical-model evaluation; not independent blind validation",
            "horizons":{}}
    for h in horizons:
        a,t,cv=select(dev,h,rich)
        m=fit(dev,h,rich,a); m["threshold"]=t; model["heads"][str(h)]=m
        layouts={r["layout"] for r in dev}; cities={weather_city(r) for r in dev}
        guard_head=guard["heads"][str(h)]
        e=evaluate(m,hold,h,guard_head,layouts)
        e["by_load"]={load:evaluate(m,s,h,guard_head,layouts) if (s:=[r for r in hold if r["load"]==load]) else {"n":0,"status":"not evaluated"}
                      for load in ("heat-only","cool-only","mixed")}
        e["cohorts"]={}
        for layout in ("known","unseen"):
            for city in ("known","unseen"):
                s=[r for r in hold if (r["layout"] in layouts)==(layout=="known") and (weather_city(r) in cities)==(city=="known")]
                e["cohorts"][layout+"_layout__"+city+"_city"]=evaluate(m,s,h,guard_head,layouts) if s else {"n":0,"status":"not evaluated"}
        report["horizons"][str(h)]={"train_only_model_selection":cv,"heldout":e}
    out.mkdir(parents=True,exist_ok=True)
    (out/"ranker_model.json").write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    (out/"ranker_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("archive","prospective","fresh"),required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    defaults={"archive":(PROJECT/"data/pairs.jsonl",PROJECT/"comparison/archive/original_scores.jsonl"),
              "prospective":(PROJECT/"data/prospective/pairs.jsonl",PROJECT/"comparison/original_scores.jsonl"),
              "fresh":(HERE/"data/pairs.jsonl",None)}
    d,s=defaults[a.panel]
    r=run(a.panel,d,s,a.out or HERE/"results"/a.panel)
    for h,v in r["horizons"].items():
        print(h,v["train_only_model_selection"].get("selected"),v["heldout"]["choices"]["learned_probability_rank"])
