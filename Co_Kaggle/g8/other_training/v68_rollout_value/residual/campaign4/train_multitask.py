"""Separate joint qualifier + component supervised shared-room model."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from train_qualifier import (HERE,EPS,MATERIAL,BASE_NAMES,RICH_STATE,RICH_DELTAS,MENU_NAMES,ROOM_NAMES,
    prepare_rows,prepare,normalizers,labels,source_weights,macro,fit_prior,prior_logit,
    support_fit,support_predict,platt,calibrated,crossed_folds,random_mask,upper_margin,select_cutoff,
    selection_key,shortlist,choice_stats,state_groups,pick,score_delta,material_mask,actual_material,
    weather_city,canonical_hash,save)
from train_ranker import sigmoid

WIDTH=4
ALPHAS=(10.,40.,160.)
TASK_WEIGHTS=(.5,2.)


def shapes(cache):
    return cache["x"].shape[1],cache["z"].shape[1]


def unpack(theta,cache):
    g,d=shapes(cache);a=g*4;b=a+d*WIDTH
    Wg=theta[:a].reshape(g,4)
    Wr=theta[a:b].reshape(d,WIDTH)
    br=theta[b:b+WIDTH]
    Vm=theta[b+WIDTH:b+5*WIDTH].reshape(WIDTH,4)
    Vl=theta[b+5*WIDTH:b+9*WIDTH].reshape(WIDTH,4)
    return Wg,Wr,br,Vm,Vl


def forward(theta,cache,offset):
    x,z,owner,count=cache["x"],cache["z"],cache["owner"],cache["count"]
    Wg,Wr,br,Vm,Vl=unpack(theta,cache)
    H=np.tanh(z@Wr+br)
    sm=np.zeros((len(x),WIDTH));se=np.zeros_like(sm);e=np.exp(H)
    np.add.at(sm,owner,H);np.add.at(se,owner,e)
    mean=sm/count[:,None];lse=np.log(se/count[:,None])
    result=x@Wg+mean@Vm+lse@Vl
    result[:,0]+=offset
    return result,(H,e,se,mean,lse,Vm,Vl)


def backwards(cache,d,aux):
    x,z,owner,count=cache["x"],cache["z"],cache["owner"],cache["count"]
    H,e,se,mean,lse,Vm,Vl=aux
    dm=d@Vm.T;dl=d@Vl.T
    dh=dm[owner]/count[owner,None]+dl[owner]*e/se[owner]
    dz=dh*(1-H*H)
    return np.concatenate(((x.T@d).ravel(),(z.T@dz).ravel(),dz.sum(axis=0),
                           (mean.T@d).ravel(),(lse.T@d).ravel()))


def objective(theta,cache,offset,y,Yscaled,w,alpha,mult):
    pred,aux=forward(theta,cache,offset)
    z=pred[:,0];error=pred[:,1:]-Yscaled
    loss=float(np.sum(w*(np.logaddexp(0.,z)-y*z+mult*(error*error).mean(axis=1)/2.))+
               .5*alpha*(theta@theta))
    grad=np.column_stack((w*(sigmoid(z)-y),w[:,None]*mult*error/3.))
    return loss,backwards(cache,grad,aux)+alpha*theta


def fit(rows,alpha,mult):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("multi-task fit requires development rows")
    m=normalizers(rows);cache=prepare(m,rows)
    Y,y=labels(rows);w=source_weights(rows)
    scale=np.sqrt(np.average(Y*Y,axis=0,weights=w));scale[scale<EPS]=1.
    Ys=Y/scale
    p=fit_prior(rows,w,y);offset=prior_logit(p,rows)
    g,d=shapes(cache);n=g*4+d*WIDTH+9*WIDTH
    theta=np.zeros(n);rng=np.random.default_rng(620487)
    a=g*4;b=a+d*WIDTH
    theta[a:b]=rng.normal(0.,.1/np.sqrt(d),d*WIDTH)
    theta[b+WIDTH:]=rng.normal(0.,.1,8*WIDTH)
    def f(q):return objective(q,cache,offset,y,Ys,w,alpha,mult)
    res=minimize(f,theta,jac=True,method="L-BFGS-B",options={"maxiter":120,"ftol":1e-10,"gtol":1e-7})
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise ValueError("nonfinite multi-task fit")
    return dict(m,alpha=alpha,multiplier=mult,architecture="rooms",prior=p,parameters=res.x.tolist(),
                component_scale=scale.tolist(),component_cap=abs(Y).max(axis=0).tolist(),
                optimizer_success=bool(res.success),optimizer_status=str(res.message))


def predict(model,rows):
    cache=prepare(model,rows)
    z,_=forward(np.array(model["parameters"]),cache,prior_logit(model["prior"],rows))
    cap=np.array(model["component_cap"])
    risk=np.clip(z[:,1:]*np.array(model["component_scale"]),-cap,cap)
    return z[:,0],risk


def oof(rows,folds,alpha,mult,support_cache=None):
    raw=np.empty(len(rows));components=np.empty((len(rows),3));supports=np.zeros(len(rows),bool)
    for f,(tr,va,_) in enumerate(folds):
        train=[rows[i] for i in tr];val=[rows[i] for i in va]
        model=fit(train,alpha,mult)
        raw[va],components[va]=predict(model,val)
        if support_cache is not None and f in support_cache:
            supports[va]=support_cache[f]
        else:
            bank,radius=support_fit(model,train)
            supports[va]=support_predict(model,val,bank,radius)
            if support_cache is not None:support_cache[f]=supports[va].copy()
    return raw,components,supports


def nested_calibrate(rows,folds,raw,alpha,mult):
    prob=np.empty(len(rows));records=[];mask=random_mask(rows);cache={}
    for tr,va,meta in folds:
        cells=sorted({(rows[i]["layout"],weather_city(rows[i])) for i in tr if mask[i]})
        ind=[];nested=[];inner_records=[]
        for layout,city in cells:
            iv=[i for i in tr if mask[i] and rows[i]["layout"]==layout and weather_city(rows[i])==city]
            it=tuple(i for i in tr if rows[i]["layout"]!=layout and weather_city(rows[i])!=city)
            if not it or not iv:continue
            if it not in cache:cache[it]=fit([rows[i] for i in it],alpha,mult)
            z,_=predict(cache[it],[rows[i] for i in iv])
            ind.extend(iv);nested.extend(z.tolist())
            inner_records.append({"validation_layout":layout,"validation_city":city,
                "fit_layouts":sorted({rows[i]["layout"] for i in it}),
                "fit_cities":sorted({weather_city(rows[i]) for i in it}),"random_rows":len(iv)})
        model=platt([rows[i] for i in ind],np.asarray(nested))
        prob[va]=calibrated(model,raw[va])
        records.append(dict(meta,random_calibration_rows=len(ind),model=model,inner_folds=inner_records))
    final=platt([r for r,m in zip(rows,mask) if m],raw[mask])
    return prob,final,records


def select(dev):
    choices=[]
    if any(r["split"]!="train" for r in dev):
        raise ValueError("multi-task selection requires development rows")
    for k in (1,2):
        rows=shortlist(dev,k);folds=crossed_folds(rows);cache={}
        Y,y=labels(rows);r=random_mask(rows);rr=[q for q,m in zip(rows,r) if m]
        base=macro(rr,abs(Y[r]))
        for a in ALPHAS:
            for mult in TASK_WEIGHTS:
                raw,risk,support=oof(rows,folds,a,mult,cache)
                prob,final_cal,cal_folds=nested_calibrate(rows,folds,raw,a,mult)
                margin=upper_margin(rows,risk)
                safe=np.zeros(len(rows),bool) if margin is None else material_mask((risk+margin).sum(axis=1),risk+margin)&support
                q,qgrid=select_cutoff(rows,prob,support);g,ggrid=select_cutoff(rows,prob,safe)
                mae=macro(rr,abs(Y[r]-risk[r]))
                choices.append({"shortlist":k,"architecture":"rooms","alpha":a,"multiplier":mult,"calibrator":final_cal,
                    "calibration_folds":cal_folds,"crossed_folds":[x[2] for x in folds],
                    "probability_cutoff":q,"guard_cutoff":g,"probability_grid":qgrid,"guard_grid":ggrid,
                    "random_brier":float(macro(rr,(prob[r]-y[r])**2)),
                    "random_component_mae":mae.tolist(),"relative_component_mae":float(np.mean(mae/np.maximum(base,EPS))),
                    "component_upper_margin":margin.tolist() if margin is not None else None,"oof_supported_pairs":int(support.sum())})
    return min(choices,key=lambda c:(selection_key(c),c["multiplier"])),choices


def freeze(dev,out):
    best,grid=select(dev)
    rows=shortlist(dev,best["shortlist"])
    m=fit(rows,best["alpha"],best["multiplier"])
    m["bank"],m["radius"]=support_fit(m,rows)
    m["calibrator"]=best["calibrator"];m["probability_cutoff"]=best["probability_cutoff"]["threshold"]
    m["guard_cutoff"]=best["guard_cutoff"]["threshold"];m["margin"]=best["component_upper_margin"]
    m["shortlist"]=best["shortlist"];m["train_sha256"]=canonical_hash(dev)
    m["features"]=[*BASE_NAMES,*RICH_STATE,*(k+"_delta" for k in RICH_DELTAS),*MENU_NAMES]
    m["room_features"]=list(ROOM_NAMES)
    development={"train_sha256":m["train_sha256"],"train_pairs":len(dev),"train_states":len(state_groups(dev)),
                 "selected":best,"development_grid":grid}
    save(m,development,out)
    return m,development


def evaluate(model,rows):
    Y,y=labels(rows);raw=np.array([score_delta(r) for r in rows]);rr=shortlist(rows,model["shortlist"])
    lookup={(r["state_id"],r["candidate_id"]):i for i,r in enumerate(rows)}
    idx=[lookup[r["state_id"],r["candidate_id"]] for r in rr]
    z,risk=predict(model,rr);prob=calibrated(model["calibrator"],z)
    support=support_predict(model,rr,model["bank"],model["radius"])
    good=np.zeros(len(rr),bool) if model["margin"] is None else material_mask((risk+model["margin"]).sum(axis=1),risk+model["margin"])&support
    def expand(v):
        a=np.zeros(len(rows),bool);a[idx]=v;return a
    choices={"emitted_v68":np.zeros(len(rows),bool),"raw_original_rank":pick(rows,raw,raw<0.),
        "native_top_without_qualification":pick(rows,raw,np.ones(len(rows),bool)),
        "material_joint_oracle":pick(rows,Y.sum(axis=1),actual_material(Y)),
        "unconstrained_total_oracle":pick(rows,Y.sum(axis=1),Y.sum(axis=1)<-EPS),
        "shortlist_material_joint_oracle":expand(pick(rr,Y[idx].sum(axis=1),actual_material(Y[idx]))),
        "learned_probability_top_unconditional":expand(pick(rr,-prob,np.ones(len(rr),bool))),
        "uncalibrated_logit_top_diagnostic":expand(pick(rr,-z,np.ones(len(rr),bool))),
        "predicted_component_rank_unmargined_diagnostic":expand(pick(rr,risk.sum(axis=1),material_mask(risk.sum(axis=1),risk))),
        "learned_probability_cutoff":expand(pick(rr,-prob,support&(prob>model["probability_cutoff"]))),
        "learned_conservative_guard":expand(pick(rr,-prob,good&(prob>model["guard_cutoff"])))}
    result={k:choice_stats(rows,Y,v) for k,v in choices.items()}
    return {"states":len(state_groups(rows)),"pairs":len(rows),"supported_pairs":int(support.sum()),"choices":result,
            "brier":float(macro(rr,(prob-y[idx])**2)),
            "uncalibrated_brier":float(macro(rr,(sigmoid(z)-y[idx])**2)),
            "calibrated_probability_constant":bool(np.ptp(prob)<=EPS),"component_mae":macro(rr,abs(risk-Y[idx])).tolist(),"zero_component_mae":macro(rr,abs(Y[idx])).tolist(),
            "details":[{"state_id":r["state_id"],"candidate_id":r["candidate_id"],"case":r["case"],"load":r["load"],
                        "native_rank":r["_native_rank"],"challenger":r["challenger"],"actual":Y[i].tolist(),
                        "proposed":{k:bool(v[i]) for k,v in choices.items()},
                        **({"probability":float(prob[j]),"uncalibrated_logit":float(z[j]),"risk":risk[j].tolist(),"supported":bool(support[j])}
                           if (j:=idx.index(i) if i in idx else None) is not None else {})} for i,r in enumerate(rows)]}


def run(prior,new,out,frozen=None):
    dev,hold=prepare_rows(prior,new)
    if not hold:raise ValueError("no holdout")
    if frozen:
        m=json.loads((frozen/"model.json").read_text())
        d=json.loads((frozen/"development_report.json").read_text())
        if canonical_hash(dev)!=m["train_sha256"] or d["train_sha256"]!=m["train_sha256"]:
            raise ValueError("frozen development signature mismatch")
    else:
        m,d=freeze(dev,out)
    report={**d,"heldout":evaluate(m,hold),"fresh_sha256":hashlib.sha256(Path(new).read_bytes()).hexdigest(),
            "promotion":"not accepted: rebound and full paired-episode validation not evaluated"}
    layouts={r["layout"] for r in dev};cities={weather_city(r) for r in dev}
    h=report["heldout"]["choices"];g=h["learned_conservative_guard"]
    report["pilot_checks"]={"nonzero_all_material_joint":g["switches"]>0 and g["nonqualifying_switches"]==0,
        "benefits_two_unseen_layouts":len(set(g["joint_layouts"])-layouts)>=2,
        "mean_components_joint":g["mean_components"][0]<-EPS and g["mean_components"][1]<-EPS and g["mean_components"][2]<=EPS,
        "mean_total_better_raw":g["mean_total"]<h["raw_original_rank"]["mean_total"]-EPS,
        "mean_total_better_v68":g["mean_total"]<-EPS}
    report["pilot_pass"]=all(report["pilot_checks"].values())
    report["cohorts"]={}
    for la in ("known","unseen"):
        for ci in ("known","unseen"):
            rr=[r for r in hold if (r["layout"] in layouts)==(la=="known") and (weather_city(r) in cities)==(ci=="known")]
            report["cohorts"][la+"_layout__"+ci+"_city"]=evaluate(m,rr) if rr else {"states":0,"status":"not evaluated"}
    report["by_scenario_source"]={s:evaluate(m,rr) if (rr:=[r for r in hold if r["scenario_source"]==s])
                                  else {"states":0,"status":"not evaluated"} for s in ("stock","official_generated")}
    report["by_load"]={s:evaluate(m,rr) if (rr:=[r for r in hold if r["load"]==s])
                                  else {"states":0,"status":"not evaluated"} for s in ("heat-only","cool-only","mixed")}
    save(m,d,out);(out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,default=HERE.parent/"campaign3/data/pairs.jsonl")
    p.add_argument("--data",type=Path,default=HERE/"data/pairs.jsonl")
    p.add_argument("--out",type=Path,default=HERE/"results_multitask")
    p.add_argument("--fit-only",action="store_true");p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    if a.fit_only:
        dev,_=prepare_rows(a.prior,a.data,True)
        m,r=freeze(dev,a.out);print("frozen",r["train_pairs"],r["train_states"],m["shortlist"],m["alpha"],m["multiplier"],m["probability_cutoff"],m["guard_cutoff"])
    else:
        r=run(a.prior,a.data,a.out,a.frozen)
        print({k:(v["switches"],v["material_joint_wins"],v["mean_total"]) for k,v in r["heldout"]["choices"].items()})
