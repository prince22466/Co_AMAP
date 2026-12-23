"""Shared component-aware within-state candidate ranker; no deployment path."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from train_residual import (EPS,MATERIAL,BASE_NAMES,RICH_STATE,RICH_DELTAS,
    read,design,score_delta,weather_city,time_interval,support_distance,canonical_hash)
from train_ranker import sigmoid,solve_logistic

ALPHAS=(10.,40.,160.,640.)
CONTRASTS=(0.,1.,4.)


def state_groups(rows):
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault(r["state_id"],[]).append(i)
    return list(groups.values())


def state_weights(rows):
    """Equal case, state within case, candidate within state."""
    states=state_groups(rows)
    ncase=len({r["case"] for r in rows})
    counts={c:sum(rows[g[0]]["case"]==c for g in states) for c in {r["case"] for r in rows}}
    w=np.zeros(len(rows))
    for g in states:
        w[g]=len(rows)/(ncase*counts[rows[g[0]]["case"]]*len(g))
    return w


def macro(rows,values):
    return np.average(np.asarray(values,dtype=float),axis=0,weights=state_weights(rows))


def validate_rows(rows):
    if not rows or len({(r["state_id"],r["candidate_id"]) for r in rows})!=len(rows):
        raise ValueError("empty or duplicate candidate data")
    cases={}
    for g in state_groups(rows):
        rr=[rows[i] for i in g]
        a=rr[0]
        same=("case","layout","weather","date","reset_at","tick","ahu","split","load",
              "incumbent","incumbent_index","score_incumbent","state_alt_count")
        if any(any(r[k]!=a[k] for k in same) for r in rr):
            raise ValueError("state metadata differs within candidate group")
        if a["state_id"]!=f'{a["case"]}:{a["tick"]}:{a["ahu"]}' or a["state_alt_count"]!=len(rr):
            raise ValueError("bad state ID or missing retained candidate")
        meta=tuple(a[k] for k in ("split","layout","weather","reset_at"))
        if cases.setdefault(a["case"],meta)!=meta or a["split"] not in ("train","holdout"):
            raise ValueError("mixed case metadata")
        for r in rr:
            if r["candidate_id"]!=r["challenger_index"] or r["candidate_id"]==r["incumbent_index"]:
                raise ValueError("invalid candidate index")
            design(r,True)
            y=np.asarray(r["adv_10"],dtype=float)
            if y.shape!=(3,) or not np.isfinite(y).all():
                raise ValueError("bad measured target")
    return rows


def validate(rows):
    validate_rows(rows)
    dev=[r for r in rows if r["split"]=="train"]; hold=[r for r in rows if r["split"]=="holdout"]
    if not dev or not hold or {r["case"] for r in dev}&{r["case"] for r in hold}:
        raise ValueError("missing or overlapping case split")
    if {r["weather"] for r in dev}&{r["weather"] for r in hold}:
        raise ValueError("weather strip overlap")
    layouts={r["layout"] for r in dev}
    known={r["case"] for r in hold if r["layout"] in layouts}
    expected={"ks18","kd28"}&{r["case"] for r in hold}
    if known!=expected:
        raise ValueError("undeclared known-layout holdout")
    for a in dev:
        for b in hold:
            if weather_city(a)==weather_city(b):
                a0,a1=time_interval(a,(10,));b0,b1=time_interval(b,(10,))
                if a0<=b1 and b0<=a1:
                    raise ValueError("overlapping actual weather exposure")
    return dev,hold


def crossed_folds(rows):
    cells=sorted({(r["layout"],weather_city(r)) for r in rows})
    folds=[]
    seen=[]
    for layout,city in cells:
        tr=[i for i,r in enumerate(rows) if r["layout"]!=layout and weather_city(r)!=city]
        va=[i for i,r in enumerate(rows) if r["layout"]==layout and weather_city(r)==city]
        if not tr or not va:
            raise ValueError("insufficient crossed development coverage; no model selection")
        seen+=va
        folds.append((tr,va,{"layout":layout,"city":city,
                     "fit_cases":sorted({rows[i]["case"] for i in tr}),
                     "validation_cases":sorted({rows[i]["case"] for i in va}),
                     "fit_pairs":len(tr),"validation_pairs":len(va),
                     "fit_states":len({rows[i]["state_id"] for i in tr}),
                     "validation_states":len({rows[i]["state_id"] for i in va})}))
    if sorted(seen)!=list(range(len(rows))):
        raise ValueError("incomplete OOF coverage")
    return folds


def normalize(rows):
    x=np.stack([design(r,True) for r in rows]);w=state_weights(rows)
    mu=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w));sd[sd<EPS]=1.
    z=np.column_stack((np.ones(len(rows)),(x-mu)/sd))
    return z,w,mu,sd


def add_contrasts(z,y,w,rows,strength):
    if strength==0:
        return z,y,w
    zz=[z];yy=[y];ww=[w]
    for g in state_groups(rows):
        pair=[(i,j) for n,i in enumerate(g) for j in g[n+1:]]
        if not pair:
            continue
        i,j=np.array(pair).T
        zz.append(z[i]-z[j]);yy.append(y[i]-y[j])
        ww.append(np.full(len(pair),strength*w[g].sum()/len(pair)))
    return np.concatenate(zz),np.concatenate(yy),np.concatenate(ww)


def ridge(z,y,w,alpha):
    a=z.T@(w[:,None]*z)+alpha*np.eye(z.shape[1])
    rhs=z.T@(w*y if y.ndim==1 else w[:,None]*y)
    return np.linalg.solve(a,rhs)


def fit_numeric(rows,alpha,contrast,use_residual):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("numeric fit requires development rows")
    z,w,mu,sd=normalize(rows)
    y=np.array([r["adv_10"] for r in rows]);total=y.sum(axis=1)
    d=np.array([score_delta(r) for r in rows])
    den=float(np.average(d*d,weights=w))
    prior=max(0.,float(np.average(d*total,weights=w)/den)) if den>0 else 0.
    res=total-prior*d
    a,b,c=add_contrasts(z,y,w,rows,contrast)
    risk_coef=ridge(a,b,c,alpha)
    a,b,c=add_contrasts(z,res,w,rows,contrast)
    res_coef=ridge(a,b,c,alpha) if use_residual else np.zeros(z.shape[1])
    return {"mean":mu.tolist(),"scale":sd.tolist(),"alpha":alpha,"contrast":contrast,
            "use_residual":use_residual,"prior_scale":prior,"residual_coef":res_coef.tolist(),
            "component_coef":risk_coef.tolist(),"residual_cap":float(abs(res).max()),
            "component_cap":abs(y).max(axis=0).tolist()}


def transform(model,rows):
    x=np.stack([design(r,True) for r in rows])
    return (x-model["mean"])/model["scale"]


def predict_numeric(model,rows):
    z=np.column_stack((np.ones(len(rows)),transform(model,rows)))
    p=model["prior_scale"]*np.array([score_delta(r) for r in rows])
    total=p+np.clip(z@np.array(model["residual_coef"]),-model["residual_cap"],model["residual_cap"])
    cap=np.array(model["component_cap"])
    components=np.clip(z@np.array(model["component_coef"]),-cap,cap)
    return p,total,components


def material_mask(total,components):
    return ((total<=-MATERIAL)&(components.sum(axis=1)<=-MATERIAL)&
            (components[:,0]<-EPS)&(components[:,1]<-EPS)&(components[:,2]<=EPS))


def actual_material(y):
    return material_mask(y.sum(axis=1),y)


def fit_qualifier(rows,alpha):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("qualification fit requires development rows")
    z,w,mu,sd=normalize(rows)
    y=actual_material(np.array([r["adv_10"] for r in rows])).astype(float)
    # Jeffreys smoothing prevents infinite offset in single-class folds.
    prevalence=(float(w@y)+.5)/(float(w.sum())+1.)
    offset=float(np.log(prevalence/(1-prevalence)))
    coef=solve_logistic(z,y,w,np.full(len(rows),offset),alpha)
    return {"mean":mu.tolist(),"scale":sd.tolist(),"alpha":alpha,
            "prevalence":prevalence,"offset":offset,"coef":coef.tolist()}


def predict_qualifier(model,rows):
    z=np.column_stack((np.ones(len(rows)),transform(model,rows)))
    return sigmoid(model["offset"]+z@np.array(model["coef"]))


def pick(rows,score,eligible):
    """Exactly one or zero sampled challengers per state; lower score wins."""
    score=np.asarray(score);eligible=np.asarray(eligible,dtype=bool)
    take=np.zeros(len(rows),dtype=bool)
    for g in state_groups(rows):
        valid=[i for i in g if eligible[i]]
        if valid:
            best=min(valid,key=lambda i:(score[i],rows[i]["candidate_id"]))
            take[best]=True
    return take


def state_stats(rows,y,chosen):
    y=np.asarray(y,dtype=float);chosen=np.asarray(chosen,dtype=bool)
    true=y.sum(axis=1);good=actual_material(y)
    states=[];values=[]
    for g in state_groups(rows):
        selected=[i for i in g if chosen[i]]
        if len(selected)>1:
            raise ValueError("multiple emitted candidates for one state")
        i=selected[0] if selected else None
        actual=y[i] if i is not None else np.zeros(3)
        best=min(0.,float(true[g].min()))
        joint_best=min([0.,*true[[j for j in g if good[j]]].tolist()])
        loss=float(actual.sum())
        states.append(rows[g[0]])
        values.append((actual,loss,best,joint_best,i))
    av=np.array([v[0] for v in values]);loss=np.array([v[1] for v in values])
    regret=loss-np.array([v[2] for v in values])
    switch=np.array([v[4] is not None for v in values])
    qualify=np.array([v[4] is not None and good[v[4]] for v in values])
    bad=switch&~qualify
    return {"states":len(states),"switches":int(switch.sum()),"correct_min_loss_states":int((regret<=EPS).sum()),
            "total_wins":int((switch&(loss<-EPS)).sum()),"total_losses":int((switch&(loss>EPS)).sum()),
            "material_joint_wins":int(qualify.sum()),"nonqualifying_switches":int(bad.sum()),
            "macro_nonqualifying_rate":float(macro(states,bad)),
            "discomfort_regressions":int((switch&(av[:,2]>EPS)).sum()),
            "mean_components":macro(states,av).tolist(),"mean_total":float(macro(states,loss)),
            "mean_unconstrained_regret":float(macro(states,regret)),
            "mean_compliant_saving":float(-macro(states,np.where(qualify,loss,0.))),
            "mean_joint_oracle_saving":float(-macro(states,[v[3] for v in values])),
            "joint_improvement_layouts":sorted({s["layout"] for s,q in zip(states,qualify) if q})}


def rank_agreement(rows,truth,pred):
    n=correct=0
    for g in state_groups(rows):
        t=np.r_[0.,truth[g]];p=np.r_[0.,pred[g]]
        for i in range(len(t)):
            for j in range(i+1,len(t)):
                n+=1
                correct+=int(np.sign(t[i]-t[j])==np.sign(p[i]-p[j]))
    return {"comparisons_including_incumbent":n,"correct_sign":correct}


def build_support(rows,model):
    z=transform(model,rows)
    bank=[{"layout":r["layout"],"load":r["load"],"z":a.tolist()} for a,r in zip(z,rows)]
    radius={}
    for a,r in zip(z,rows):
        d=support_distance(a,r["load"],bank,exclude_layout=r["layout"])
        if d is not None:
            radius[r["load"]]=max(radius.get(r["load"],0.),d)
    return bank,radius


def in_support(rows,model,bank,radius):
    z=transform(model,rows)
    ret=[]
    for a,r in zip(z,rows):
        d=support_distance(a,r["load"],bank);limit=radius.get(r["load"])
        ret.append(d is not None and limit is not None and d<=limit+EPS)
    return np.asarray(ret,dtype=bool)


def oof_numeric(rows,folds,alpha,contrast,residual,with_support=False):
    pred=np.empty((len(rows),5));support=np.zeros(len(rows),bool)
    for tr,va,_ in folds:
        train=[rows[i] for i in tr];val=[rows[i] for i in va]
        model=fit_numeric(train,alpha,contrast,residual)
        prior,total,comp=predict_numeric(model,val)
        pred[va]=np.column_stack((prior,total,comp))
        if with_support:
            bank,radius=build_support(train,model)
            support[va]=in_support(val,model,bank,radius)
    return pred,support


def oof_probability(rows,folds,alpha):
    pred=np.empty(len(rows))
    for tr,va,_ in folds:
        m=fit_qualifier([rows[i] for i in tr],alpha)
        pred[va]=predict_qualifier(m,[rows[i] for i in va])
    return pred


def select_numeric(rows,folds):
    y=np.array([r["adv_10"] for r in rows]);true=y.sum(axis=1)
    zero=macro(rows,abs(y))
    candidates=[]
    for alpha in ALPHAS:
        for contrast in CONTRASTS:
            for residual in (False,True):
                p,_=oof_numeric(rows,folds,alpha,contrast,residual)
                total,comp=p[:,1],p[:,2:]
                safe=pick(rows,total,material_mask(total,comp))
                ungated=pick(rows,total,total<-EPS)
                stats=state_stats(rows,y,safe)
                err=macro(rows,abs(comp-y))
                candidates.append({"alpha":alpha,"contrast":contrast,"use_residual":residual,
                    "component_mae":err.tolist(),"relative_component_mae":float(np.mean(err/np.maximum(zero,EPS))),
                    "component_choice_stats":stats,
                    "unconstrained_regret":state_stats(rows,y,ungated)["mean_unconstrained_regret"]})
    best=min(candidates,key=lambda c:(round(c["component_choice_stats"]["macro_nonqualifying_rate"],12),
                -round(c["component_choice_stats"]["mean_compliant_saving"],12),
                round(c["relative_component_mae"],12),round(c["unconstrained_regret"],12),
                -c["alpha"],c["use_residual"],c["contrast"]))
    return best,candidates


def select_qualifier(rows,folds):
    target=actual_material(np.array([r["adv_10"] for r in rows])).astype(float)
    diagnostics=[]
    for alpha in ALPHAS:
        p=oof_probability(rows,folds,alpha)
        diagnostics.append({"alpha":alpha,"oof_brier":float(macro(rows,(p-target)**2))})
    best=min(diagnostics,key=lambda c:(round(c["oof_brier"],12),-c["alpha"]))
    return best,diagnostics


def learn_gate(rows,oof,prob,support):
    y=np.array([r["adv_10"] for r in rows])
    target=np.column_stack((y.sum(axis=1),y))
    pred=oof[:,1:]
    # Worst optimistic OOF error across candidates in each matched state.
    state_errors=np.stack([(target[g]-pred[g]).max(axis=0) for g in state_groups(rows)])
    margin=np.maximum(0.,state_errors.max(axis=0))
    upper=pred+margin
    mask=material_mask(upper[:,0],upper[:,1:])&support
    entries=[]
    for threshold in sorted(set([0.,1.,*prob.tolist()])):
        chosen=pick(rows,pred[:,0],mask&(prob>threshold))
        stats=state_stats(rows,y,chosen)
        entries.append({"threshold":float(threshold),"stats":stats})
    valid=[e for e in entries if e["stats"]["nonqualifying_switches"]==0 and
           e["stats"]["material_joint_wins"]>0 and len(e["stats"]["joint_improvement_layouts"])>=2]
    best=max(valid,key=lambda e:(e["stats"]["mean_compliant_saving"],e["threshold"])) if valid else None
    return {"optimistic_error_margin":margin.tolist(),"threshold":best["threshold"] if best else 1.,
            "status":"empirical OOF guard; not statistical safety guarantee" if best else
                     "abstain: no OOF cutoff with joint gains on two layouts and zero violating switches",
            "selection":entries,"oof_supported_pairs":int(support.sum())}


def evaluate(rows,numeric,qualifier,gate,dev_layouts):
    y=np.array([r["adv_10"] for r in rows]);true=y.sum(axis=1)
    raw=np.array([score_delta(r) for r in rows])
    prior,total,comp=predict_numeric(numeric,rows)
    prob=predict_qualifier(qualifier,rows)
    support=in_support(rows,numeric,gate["bank"],gate["support_radius"])
    upper=np.column_stack((total,comp))+gate["optimistic_error_margin"]
    good=actual_material(y)
    choices={
        "emitted_v68":np.zeros(len(rows),bool),
        "raw_original_rank":pick(rows,raw,raw<0.),
        "calibrated_prior_rank":pick(rows,prior,prior<-EPS),
        "learned_total_rank":pick(rows,total,total<-EPS),
        "predicted_component_rank":pick(rows,total,material_mask(total,comp)),
        "joint_qualified_guard":pick(rows,total,material_mask(upper[:,0],upper[:,1:])&support&(prob>gate["threshold"])),
        "unconstrained_oracle":pick(rows,true,true<-EPS),
        "material_joint_oracle":pick(rows,true,good),
    }
    stats={k:state_stats(rows,y,v) for k,v in choices.items()}
    new_layouts=set()
    for layout in sorted({r["layout"] for r in rows}-set(dev_layouts)):
        ix=np.array([r["layout"]==layout for r in rows]);rr=[r for r,v in zip(rows,ix) if v]
        raw_stats=state_stats(rr,y[ix],choices["raw_original_rank"][ix])
        model_stats=state_stats(rr,y[ix],choices["learned_total_rank"][ix])
        if model_stats["mean_total"]<raw_stats["mean_total"]-EPS:
            new_layouts.add(layout)
    guard=stats["joint_qualified_guard"]
    check={"total_rank_beats_raw_regret":stats["learned_total_rank"]["mean_unconstrained_regret"]<
                                        stats["raw_original_rank"]["mean_unconstrained_regret"]-EPS,
           "total_rank_beats_prior_regret":stats["learned_total_rank"]["mean_unconstrained_regret"]<
                                        stats["calibrated_prior_rank"]["mean_unconstrained_regret"]-EPS,
           "total_rank_beats_v68_regret":stats["learned_total_rank"]["mean_unconstrained_regret"]<
                                        stats["emitted_v68"]["mean_unconstrained_regret"]-EPS,
           "total_rank_benefits_two_unseen_layouts":len(new_layouts)>=2,
           "guard_nonzero_all_material_joint":guard["switches"]>0 and guard["nonqualifying_switches"]==0,
           "guard_benefits_two_unseen_layouts":len(set(guard["joint_improvement_layouts"])-set(dev_layouts))>=2,
           "guard_mean_energy_carbon_down_without_discomfort_increase":
              guard["mean_components"][0]<-EPS and guard["mean_components"][1]<-EPS and
              guard["mean_components"][2]<=EPS}
    return {"pairs":len(rows),"states":len(state_groups(rows)),"supported_pairs":int(support.sum()),"choices":stats,
            "checks":check,"rank_transfer_pass":all(v for k,v in check.items() if k.startswith("total_rank")),
            "guarded_pilot_pass":all(v for k,v in check.items() if k.startswith("guard_")),
            "unseen_layouts_with_total_rank_gain":sorted(new_layouts),
            "total_mae":{"zero":float(macro(rows,abs(true))),"calibrated_prior":float(macro(rows,abs(prior-true))),
                         "learned":float(macro(rows,abs(total-true)))},
            "component_mae":{"zero":macro(rows,abs(y)).tolist(),"direct":macro(rows,abs(comp-y)).tolist()},
            "qualification_brier":float(macro(rows,(prob-good.astype(float))**2)),
            "within_state_pair_ranking":{"native":rank_agreement(rows,true,raw),"learned":rank_agreement(rows,true,total)},
            "pairs_detail":[{"state_id":r["state_id"],"candidate_id":r["candidate_id"],"case":r["case"],
                "load":r["load"],"incumbent":r["incumbent"],"challenger":r["challenger"],"raw_delta":float(raw[i]),
                "predicted_total":float(total[i]),"components":comp[i].tolist(),"joint_probability":float(prob[i]),
                "actual":y[i].tolist(),"supported":bool(support[i]),
                "selected":{k:bool(v[i]) for k,v in choices.items()}} for i,r in enumerate(rows)]}


def fit_development(dev):
    validate_rows(dev)
    if any(r["split"]!="train" for r in dev):
        raise ValueError("development-only freeze refuses held-out rows")
    folds=crossed_folds(dev)
    best,grid=select_numeric(dev,folds)
    qbest,qgrid=select_qualifier(dev,folds)
    oof,support=oof_numeric(dev,folds,best["alpha"],best["contrast"],best["use_residual"],True)
    prob=oof_probability(dev,folds,qbest["alpha"])
    gate=learn_gate(dev,oof,prob,support)
    num=fit_numeric(dev,best["alpha"],best["contrast"],best["use_residual"])
    clf=fit_qualifier(dev,qbest["alpha"])
    gate["bank"],gate["support_radius"]=build_support(dev,num)
    model={"features":[*BASE_NAMES,*RICH_STATE,*(k+"_delta" for k in RICH_DELTAS)],
           "train_sha256":canonical_hash(dev),"numeric":num,"qualifier":clf,"guard":gate}
    development={"train_sha256":model["train_sha256"],"train_pairs":len(dev),"train_states":len(state_groups(dev)),
                 "train_cases":sorted({r["case"] for r in dev}),
                 "crossed_development_folds":[f[2] for f in folds],"numeric_grid":grid,"numeric_selected":best,
                 "qualifier_grid":qgrid,"qualifier_selected":qbest,
                 "guard":{k:v for k,v in gate.items() if k!="bank"}}
    return model,development


def save_development(model,development,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"model.json").write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    (out/"development_report.json").write_text(json.dumps(development,indent=2,allow_nan=False)+"\n")


def train(data,out,frozen=None):
    rows=read(data);dev,hold=validate(rows)
    if frozen is None:
        model,development=fit_development(dev)
    else:
        model=json.loads((Path(frozen)/"model.json").read_text())
        development=json.loads((Path(frozen)/"development_report.json").read_text())
        if model["train_sha256"]!=canonical_hash(dev) or development["train_sha256"]!=model["train_sha256"]:
            raise ValueError("frozen development model does not match canonical training records")
    num,clf,gate=model["numeric"],model["qualifier"],model["guard"]
    layouts={r["layout"] for r in dev};cities={weather_city(r) for r in dev}
    report={**development,"data_sha256":hashlib.sha256(Path(data).read_bytes()).hexdigest(),
            "heldout_pairs":len(hold),"heldout_states":len(state_groups(hold)),
            "holdout_cases":sorted({r["case"] for r in hold}),
            "heldout":evaluate(hold,num,clf,gate,layouts),"promotion":"not accepted",
            "full_8640_step_policy":"not evaluated","rebound":"not evaluated (50-minute labels)"}
    summary_path=Path(data).parent/"capture_summary.json"
    if summary_path.exists():
        receipt_summary=json.loads(summary_path.read_text())
        counts={c:sum(r["case"]==c for r in rows) for c in receipt_summary}
        with (HERE/"manifest.tsv").open() as manifest:
            expected={r["case"] for r in csv.DictReader(manifest,delimiter="\t")}
        if set(counts)!=expected:
            raise ValueError("capture summary omits a preregistered case")
        if not {r["case"] for r in rows}<=set(counts) or any(
            counts[c]!=receipt_summary[c]["pairs"] for c in receipt_summary):
            raise ValueError("capture summary mismatch")
        report["planned_case_counts"]=counts
        report["planned_cases_without_pairs"]=[c for c,n in counts.items() if n==0]
    groups={}
    for lay in ("known","unseen"):
        for city in ("known","unseen"):
            rr=[r for r in hold if (r["layout"] in layouts)==(lay=="known") and (weather_city(r) in cities)==(city=="known")]
            groups[lay+"_layout__"+city+"_city"]=evaluate(rr,num,clf,gate,layouts) if rr else {"states":0,"status":"not evaluated"}
    report["cohorts"]=groups
    report["by_load"]={m:evaluate(rr,num,clf,gate,layouts) if (rr:=[r for r in hold if r["load"]==m])
                          else {"states":0,"status":"not evaluated"} for m in ("heat-only","cool-only","mixed")}
    out=Path(out)
    save_development(model,development,out)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data/pairs.jsonl")
    p.add_argument("--out",type=Path,default=HERE/"results")
    p.add_argument("--fit-only",action="store_true",help="freeze model from a development-only JSONL")
    p.add_argument("--frozen",type=Path,help="evaluate with an existing frozen development artifact")
    a=p.parse_args()
    if a.fit_only:
        if a.frozen is not None:
            p.error("--fit-only and --frozen are mutually exclusive")
        m,d=fit_development(read(a.data))
        save_development(m,d,a.out)
        print("frozen",d["train_pairs"],"pairs",d["train_states"],"states",d["numeric_selected"])
        raise SystemExit(0)
    r=train(a.data,a.out,a.frozen)
    print("pairs/states:",r["train_pairs"],r["train_states"],r["heldout_pairs"],r["heldout_states"])
    print("selected",r["numeric_selected"]["alpha"],r["numeric_selected"]["contrast"],r["numeric_selected"]["use_residual"])
    print("guard",r["guard"]["status"])
    print({k:(v["switches"],v["correct_min_loss_states"],v["mean_total"]) for k,v in r["heldout"]["choices"].items()})
