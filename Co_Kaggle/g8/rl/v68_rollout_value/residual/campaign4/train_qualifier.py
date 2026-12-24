"""State-level native-challenger qualification with source-aware active development."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"campaign3"))
from train_softmax import (room_matrix,ROOM_NAMES,parameter_count,forward,backprop)
from train_listwise import (read,validate_rows,state_groups,crossed_folds,actual_material,
                            material_mask,pick,state_stats)
from train_residual import (EPS,MATERIAL,BASE_NAMES,RICH_STATE,RICH_DELTAS,design,score_delta,
    canonical_hash,weather_city,time_interval,support_distance)
from train_ranker import sigmoid

ALPHAS=(1.,10.,40.,160.)
MENU_NAMES=("captured_menu_count","min_native_delta","median_native_delta","max_native_delta",
            "sd_native_delta","second_minus_first_native_delta","native_rank_fraction","native_delta_above_best")
RANDOM_SOURCES={"prior_random","fresh_random"}


def source_kind(row):
    """Sampling provenance, never an inference feature."""
    if row.get("_source")=="prior_random":
        return "prior_random"
    # Campaign4 collector must identify active vs coverage sampling explicitly.
    for field in ("acquisition_kind","acquisition_source","sampling_source","sampling_kind"):
        if field in row:
            kind=str(row[field]).lower()
            if "active" in kind or "disagree" in kind:
                return "fresh_active"
            if "random" in kind or "cover" in kind:
                return "fresh_random" if row["split"]=="train" else "test_random"
    raise ValueError(f"missing active/random acquisition classification: {row['state_id']}")


def prepare_rows(prior_path,new_path,fit_only=False):
    prior=[dict(r,_source="prior_random",scenario_source="stock") for r in read(prior_path) if r["split"]=="train"]
    new=read(new_path)
    if fit_only and any(r["split"]!="train" for r in new):
        raise ValueError("fit-only freezes refuse fresh holdout examples")
    new=[dict(r,_source=source_kind(r)) for r in new]
    if any(r["split"]=="holdout" and r["_source"]!="test_random" for r in new):
        raise ValueError("active holdout data not allowed")
    for r in new:
        scores=r["native_menu_scores"];indices=r["native_menu_indices"];rank=r["native_rank"]
        if (len(scores)!=len(indices) or not 0<=rank<len(scores)
             or indices[rank]!=r["candidate_id"] or scores[rank]!=r["score_challenger"]
             or indices[0]!=r["native_best_index"] or any(a>b for a,b in zip(scores,scores[1:]))):
            raise ValueError("native menu provenance mismatch")
        if r["scenario_source"] not in ("stock","official_generated"):
            raise ValueError("unknown scenario source")
        if r["scenario_source"]=="official_generated" and r.get("generator_seed") is None:
            raise ValueError("generated layout missing seed provenance")
    rows=prior+new
    validate_rows(rows)
    for r in rows:room_matrix(r)
    if len({r["state_id"] for r in prior}&{r["state_id"] for r in new}):
        raise ValueError("duplicate state across prior and new corpus")
    # Common sampled menu summary; full native menu provenance may be in new receipts
    # but is not present for every historical prior state.
    augmented=[]
    for group in state_groups(rows):
        rr=sorted([rows[i] for i in group],key=lambda r:(score_delta(r),r["candidate_id"]))
        d=np.array([score_delta(r) for r in rr])
        summary=[float(len(d)),float(d.min()),float(np.median(d)),float(d.max()),float(d.std()),
                 float(d[1]-d[0]) if len(d)>1 else 0.]
        if len({r["_source"] for r in rr})!=1:
            raise ValueError("state acquisition source differs across candidates")
        if rr[0]["_source"]!="prior_random":
            ref=rr[0]
            if any(r["native_menu_scores"]!=ref["native_menu_scores"] or r["native_menu_indices"]!=ref["native_menu_indices"] for r in rr):
                raise ValueError("shared native menu differs within state")
            retained=any(r["native_rank"]==0 for r in rr)
        else:
            retained=None  # historical capture did not retain the full menu
        for i,r in enumerate(rr):
            item=dict(r,_native_rank=i,_native_best_retained=retained,
                      _menu=summary+[i/max(1,len(rr)-1),float(d[i]-d[0])])
            # Cache deterministic causal transformations once; discard any input
            # cache and recompute rather than trust serialized derived features.
            item.pop("_cached_design",None);item.pop("_cached_room",None)
            item["_cached_design"]=design4(item).tolist()
            item["_cached_room"]=room_matrix(item).tolist()
            augmented.append(item)
    dev=[r for r in augmented if r["split"]=="train"]
    hold=[r for r in augmented if r["split"]=="holdout"]
    if not dev:
        raise ValueError("empty development")
    if hold:
        if {r["case"] for r in dev}&{r["case"] for r in hold}:
            raise ValueError("case split overlap")
        if {r["weather"] for r in dev}&{r["weather"] for r in hold}:
            raise ValueError("weather strip overlap")
        gs=lambda rr:{r["generator_seed"] for r in rr if r["scenario_source"]=="official_generated"}
        if gs(dev)&gs(hold):
            raise ValueError("generated layout seed overlap")
        layouts={r["layout"] for r in dev}
        with (HERE/"manifest.tsv").open() as manifest:
            expected={r["case"] for r in csv.DictReader(manifest,delimiter="\t") if r["cohort"].startswith("known layout")}
        if {r["case"] for r in hold if r["layout"] in layouts}!=expected&{r["case"] for r in hold}:
            raise ValueError("undeclared known-layout holdout")
        for a in dev:
            for b in hold:
                if weather_city(a)==weather_city(b):
                    a0,a1=time_interval(a,(10,));b0,b1=time_interval(b,(10,))
                    if a0<=b1 and b0<=a1:
                        raise ValueError("overlapping actual weather exposure")
    return dev,hold


def shortlist(rows,k):
    return [r for r in rows if r["_native_rank"]<k]


def source_weights(rows):
    states=state_groups(rows)
    sources={rows[g[0]]["_source"] for g in states}
    cases={s:{rows[g[0]]["case"] for g in states if rows[g[0]]["_source"]==s} for s in sources}
    counts={(s,c):sum(rows[g[0]]["_source"]==s and rows[g[0]]["case"]==c for g in states)
            for s in sources for c in cases[s]}
    w=np.zeros(len(rows))
    for g in states:
        r=rows[g[0]];s,c=r["_source"],r["case"]
        w[g]=len(rows)/(len(sources)*len(cases[s])*counts[s,c]*len(g))
    return w


def macro(rows,values):
    return np.average(np.asarray(values,dtype=float),axis=0,weights=source_weights(rows))


def design4(row):
    x=np.asarray(row["_cached_design"],dtype=float) if "_cached_design" in row else np.r_[design(row,True),np.asarray(row["_menu"],dtype=float)]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite state-context features")
    return x


def room_context(row):
    return np.asarray(row["_cached_room"],dtype=float) if "_cached_room" in row else room_matrix(row)


def normalizers(rows):
    w=source_weights(rows)
    x=np.stack([design4(r) for r in rows])
    mu=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w));sd[sd<EPS]=1.
    z=[room_context(r) for r in rows]
    rw=np.concatenate([np.full(len(q),w[i]/len(q)) for i,q in enumerate(z)])
    flat=np.concatenate(z)
    rmu=np.average(flat,axis=0,weights=rw)
    rsd=np.sqrt(np.average((flat-rmu)**2,axis=0,weights=rw));rsd[rsd<EPS]=1.
    return {"mean":mu.tolist(),"scale":sd.tolist(),"room_mean":rmu.tolist(),"room_scale":rsd.tolist()}


def prepare(model,rows):
    g=(np.stack([design4(r) for r in rows])-model["mean"])/model["scale"]
    x=np.column_stack((np.ones(len(rows)),g))
    room=[(room_context(r)-model["room_mean"])/model["room_scale"] for r in rows]
    count=np.asarray([len(z) for z in room]);owner=np.repeat(np.arange(len(rows)),count)
    z=np.concatenate(room)
    support=np.column_stack((g,np.stack([a.mean(axis=0) for a in room])))
    return {"x":x,"z":z,"owner":owner,"count":count,"support_z":support}


def labels(rows):
    y=np.array([r["adv_10"] for r in rows])
    return y,actual_material(y).astype(float)


def fit_prior(rows,w,y):
    d=np.array([score_delta(r) for r in rows])
    scale=max(EPS,float(np.sqrt(np.average(d*d,weights=w))))
    x=np.column_stack((np.ones(len(rows)),-d/scale))
    prev=(float(w@y)+.5)/(float(w.sum())+1.)
    offset=np.log(prev/(1-prev))
    def fun(q):
        z=offset+x@q
        loss=float(np.sum(w*(np.logaddexp(0.,z)-y*z))+.5*(q@q))
        return loss,x.T@(w*(sigmoid(z)-y))+q
    res=minimize(fun,np.zeros(2),jac=True,method="L-BFGS-B",bounds=[(None,None),(0.,None)],
                 options={"maxiter":100,"ftol":1e-10,"gtol":1e-8})
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise ValueError("nonfinite state prior")
    return {"scale":scale,"intercept":float(offset+res.x[0]),"coefficient":float(res.x[1])}


def prior_logit(p,rows):
    return p["intercept"]-p["coefficient"]*np.array([score_delta(r) for r in rows])/p["scale"]


def risk_design(theta,cache,architecture,offset):
    _,aux=forward(theta,cache,architecture,offset)
    if architecture=="rooms":
        mean,lse=aux[3],aux[4]
        return np.column_stack((cache["x"],mean,lse))
    return cache["x"]


def fit(rows,architecture,alpha,with_risk=True):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("qualifier fit requires development rows")
    m=normalizers(rows);cache=prepare(m,rows)
    Y,y=labels(rows);w=source_weights(rows)
    p=fit_prior(rows,w,y);offset=prior_logit(p,rows)
    theta=np.zeros(parameter_count(cache,architecture));success=True;status="prior only"
    if architecture!="prior":
        if architecture=="rooms":
            rng=np.random.default_rng(620487)
            g=cache["x"].shape[1];d=cache["z"].shape[1];width=4
            theta[g:g+d*width]=rng.normal(0.,.1/np.sqrt(d),d*width)
            theta[g+(d+1)*width:]=rng.normal(0.,.1,2*width)
        def fun(q):
            z,aux=forward(q,cache,architecture,offset)
            loss=float(np.sum(w*(np.logaddexp(0.,z)-y*z))+.5*alpha*(q@q))
            dv=w*(sigmoid(z)-y)
            return loss,backprop(q,cache,architecture,dv,aux)+alpha*q
        res=minimize(fun,theta,jac=True,method="L-BFGS-B",
                    options={"maxiter":120,"ftol":1e-10,"gtol":1e-7})
        if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
            raise ValueError("nonfinite qualifier fit")
        theta=res.x;success=bool(res.success);status=str(res.message)
    result=dict(m,architecture=architecture,alpha=alpha,prior=p,parameters=theta.tolist(),
                optimizer_success=success,optimizer_status=status)
    if with_risk:
        rd=risk_design(theta,cache,architecture,offset)
        risk_alpha=160. if alpha is None else alpha
        risk=np.linalg.solve(rd.T@(w[:,None]*rd)+risk_alpha*np.eye(rd.shape[1]),rd.T@(w[:,None]*Y))
        result.update(component_coef=risk.tolist(),component_cap=abs(Y).max(axis=0).tolist())
    return result


def predict_logits(model,rows):
    cache=prepare(model,rows)
    p=prior_logit(model["prior"],rows)
    return forward(np.asarray(model["parameters"]),cache,model["architecture"],p)[0]


def predict(model,rows):
    cache=prepare(model,rows);theta=np.asarray(model["parameters"])
    p=prior_logit(model["prior"],rows)
    z,_=forward(theta,cache,model["architecture"],p)
    rd=risk_design(theta,cache,model["architecture"],p)
    cap=np.array(model["component_cap"])
    risk=np.clip(rd@np.array(model["component_coef"]),-cap,cap)
    return z,risk


def support_fit(model,rows):
    Z=prepare(model,rows)["support_z"]
    bank=[{"layout":r["layout"],"load":r["load"],"z":z.tolist()} for r,z in zip(rows,Z)]
    radius={}
    for r,z in zip(rows,Z):
        d=support_distance(z,r["load"],bank,exclude_layout=r["layout"])
        if d is not None:radius[r["load"]]=max(radius.get(r["load"],0.),d)
    return bank,radius


def support_predict(model,rows,bank,radius):
    Z=prepare(model,rows)["support_z"];ok=[]
    for r,z in zip(rows,Z):
        d=support_distance(z,r["load"],bank);limit=radius.get(r["load"])
        ok.append(d is not None and limit is not None and d<=limit+EPS)
    return np.asarray(ok,bool)


def oof(rows,folds,architecture,alpha,support_cache=None):
    raw=np.empty(len(rows));components=np.empty((len(rows),3));supports=np.zeros(len(rows),bool)
    for f,(tr,va,_) in enumerate(folds):
        train=[rows[i] for i in tr];val=[rows[i] for i in va]
        model=fit(train,architecture,alpha)
        raw[va],components[va]=predict(model,val)
        if support_cache is not None and f in support_cache:
            supports[va]=support_cache[f]
        else:
            bank,radius=support_fit(model,train)
            supports[va]=support_predict(model,val,bank,radius)
            if support_cache is not None:support_cache[f]=supports[va].copy()
    return raw,components,supports


def random_mask(rows):
    return np.array([r["_source"] in RANDOM_SOURCES for r in rows],bool)


def platt(rows,raw):
    if not rows:
        return {"scale":1.,"intercept":0.,"status":"no random calibration coverage"}
    if any(r["_source"] not in RANDOM_SOURCES or r["split"]!="train" for r in rows):
        raise ValueError("Platt fit requires random development rows only")
    _,y=labels(rows);w=source_weights(rows)
    if not (y==1.).any() or not (y==0.).any():
        prev=(float(w@y)+.5)/(float(w.sum())+1.)
        return {"scale":0.,"intercept":float(np.log(prev/(1-prev))),"status":"one-class smoothed prevalence"}
    def fun(q):
        z=q[0]*raw+q[1]
        loss=float(np.sum(w*(np.logaddexp(0.,z)-y*z))+.5*((q[0]-1.)**2+q[1]**2))
        d=w*(sigmoid(z)-y)
        return loss,np.array([d@raw+q[0]-1.,d.sum()+q[1]])
    res=minimize(fun,np.array([1.,0.]),jac=True,method="L-BFGS-B",bounds=[(0.,None),(None,None)],
                 options={"maxiter":100,"ftol":1e-10,"gtol":1e-8})
    if not np.isfinite(res.x).all():raise ValueError("nonfinite probability calibration")
    return {"scale":float(res.x[0]),"intercept":float(res.x[1]),"status":"random OOF Platt"}


def calibrated(model,raw):
    return sigmoid(model["scale"]*raw+model["intercept"])


def cross_calibrate(rows,folds,raw,architecture,alpha):
    """Nested calibration: even the OOF-producing inner models exclude the outer cell."""
    prob=np.empty(len(rows));records=[]
    mask=random_mask(rows)
    cache={}
    for tr,va,meta in folds:
        # Fit calibration only on genuinely out-of-group scores constructed
        # inside the outer training pool. Reusing the other outer-fold logits
        # here would indirectly let their models see outer validation outcomes.
        cells=sorted({(rows[i]["layout"],weather_city(rows[i])) for i in tr if mask[i]})
        ind=[];nested=[];inner_records=[]
        for layout,city in cells:
            iv=[i for i in tr if mask[i] and rows[i]["layout"]==layout and weather_city(rows[i])==city]
            it=tuple(i for i in tr if rows[i]["layout"]!=layout and weather_city(rows[i])!=city)
            if not it or not iv:
                continue
            if it not in cache:
                cache[it]=fit([rows[i] for i in it],architecture,alpha,with_risk=False)
            z=predict_logits(cache[it],[rows[i] for i in iv])
            ind.extend(iv);nested.extend(z.tolist())
            inner_records.append({"validation_layout":layout,"validation_city":city,
                "fit_layouts":sorted({rows[i]["layout"] for i in it}),
                "fit_cities":sorted({weather_city(rows[i]) for i in it}),"random_rows":len(iv)})
        model=platt([rows[i] for i in ind],np.asarray(nested))
        prob[va]=calibrated(model,raw[va])
        records.append(dict(meta,random_calibration_rows=len(ind),model=model,inner_folds=inner_records))
    final=platt([r for r,m in zip(rows,mask) if m],raw[mask])
    return prob,final,records


def choice_stats(rows,Y,chosen):
    y=np.asarray(Y);t=y.sum(axis=1);good=actual_material(y)
    states=[];values=[]
    for g in state_groups(rows):
        ii=[i for i in g if chosen[i]]
        if len(ii)>1:raise ValueError("more than one choice per state")
        i=ii[0] if ii else None
        a=y[i] if i is not None else np.zeros(3)
        states.append(rows[g[0]])
        values.append((a,i is not None,i is not None and good[i],min(0.,float(t[g].min()))))
    a=np.stack([v[0] for v in values]);s=np.array([v[1] for v in values]);q=np.array([v[2] for v in values])
    loss=a.sum(axis=1);regret=loss-np.array([v[3] for v in values])
    return {"states":len(states),"switches":int(s.sum()),"material_joint_wins":int(q.sum()),
            "nonqualifying_switches":int((s&~q).sum()),"total_wins":int((s&(loss<-EPS)).sum()),
            "total_losses":int((s&(loss>EPS)).sum()),"discomfort_regressions":int((s&(a[:,2]>EPS)).sum()),
            "correct_min_loss_choices":int((regret<=EPS).sum()),
            "mean_components":macro(states,a).tolist(),"mean_total":float(macro(states,loss)),
            "mean_compliant_saving":float(-macro(states,np.where(q,loss,0.))),
            "mean_unconstrained_regret":float(macro(states,regret)),
            "joint_layouts":sorted({r["layout"] for r,v in zip(states,q) if v})}


def select_cutoff(rows,prob,eligible):
    Y,_=labels(rows);r=random_mask(rows)
    rr=[x for x,m in zip(rows,r) if m]
    top=[max(prob[i] for i in g if eligible[i]) for g in state_groups(rows) if any(eligible[i] for i in g)]
    thresholds=sorted(set([0.,*top,1.]))
    if top and min(top)>0.:
        thresholds.insert(0,float(np.nextafter(min(top),-np.inf)))
    grid=[]
    for thr in thresholds:
        chosen=pick(rows,-prob,eligible&(prob>thr))
        all_stats=choice_stats(rows,Y,chosen)
        random_stats=choice_stats(rr,Y[r],chosen[r]) if rr else {"mean_compliant_saving":0.,"joint_layouts":[]}
        grid.append({"threshold":float(thr),"all":all_stats,"random":random_stats})
    valid=[g for g in grid if g["all"]["nonqualifying_switches"]==0 and
           len(g["random"]["joint_layouts"])>=2 and g["random"]["mean_compliant_saving"]>0.]
    best=max(valid,key=lambda g:(g["random"]["mean_compliant_saving"],g["all"]["mean_compliant_saving"],g["threshold"])) if valid else grid[-1]
    return best,grid


def upper_margin(rows,risk):
    rr=random_mask(rows);Y,_=labels(rows)
    return np.maximum(0.,(Y[rr]-risk[rr]).max(axis=0)) if rr.any() else None


def selection(dev):
    if not dev or any(r["split"]!="train" for r in dev):
        raise ValueError("state qualifier selection requires development rows")
    choices=[]
    for k in (1,2):
        rows=shortlist(dev,k);folds=crossed_folds(rows);support_cache={}
        Y,y=labels(rows);r=random_mask(rows)
        if not r.any():raise ValueError("no random development coverage")
        rr=[q for q,m in zip(rows,r) if m]
        base=macro(rr,abs(Y[r]))
        for arch,a in [("prior",None)]+[(m,a) for m in ("global","rooms") for a in ALPHAS]:
            raw,risk,support=oof(rows,folds,arch,a,support_cache)
            prob,final_cal,cal_folds=cross_calibrate(rows,folds,raw,arch,a)
            margin=upper_margin(rows,risk)
            safe=np.zeros(len(rows),bool) if margin is None else material_mask((risk+margin).sum(axis=1),risk+margin)&support
            q,qgrid=select_cutoff(rows,prob,support)
            g,ggrid=select_cutoff(rows,prob,safe)
            mae=macro(rr,abs(Y[r]-risk[r]))
            choices.append({"shortlist":k,"architecture":arch,"alpha":a,"calibrator":final_cal,
                "calibration_folds":cal_folds,"crossed_folds":[x[2] for x in folds],
                "probability_cutoff":q,"guard_cutoff":g,"probability_grid":qgrid,"guard_grid":ggrid,
                "random_brier":float(macro(rr,(prob[r]-y[r])**2)),
                "random_component_mae":mae.tolist(),"relative_component_mae":float(np.mean(mae/np.maximum(base,EPS))),
                "component_upper_margin":margin.tolist() if margin is not None else None,
                "oof_supported_pairs":int(support.sum())})
    return min(choices,key=selection_key),choices


def selection_key(c):
    return (-round(c["guard_cutoff"]["random"]["mean_compliant_saving"],12),
            -round(c["probability_cutoff"]["random"]["mean_compliant_saving"],12),
            round(c["random_brier"],12),round(c["relative_component_mae"],12),
            c["shortlist"],{"prior":0,"global":1,"rooms":2}[c["architecture"]],
            -float("inf") if c["alpha"] is None else -c["alpha"])


def freeze_model(dev,best):
    rows=shortlist(dev,best["shortlist"])
    m=fit(rows,best["architecture"],best["alpha"])
    m["bank"],m["radius"]=support_fit(m,rows)
    m["calibrator"]=best["calibrator"];m["probability_cutoff"]=best["probability_cutoff"]["threshold"]
    m["guard_cutoff"]=best["guard_cutoff"]["threshold"];m["margin"]=best["component_upper_margin"]
    m["shortlist"]=best["shortlist"]
    return m


def evaluate(model,rows):
    # All choices measured over identical sampled-state menu; prediction on retained shortlist.
    Y,y=labels(rows);raw=np.array([score_delta(r) for r in rows]);rr=shortlist(rows,model["shortlist"])
    lookup={(r["state_id"],r["candidate_id"]):i for i,r in enumerate(rows)}
    idx=[lookup[r["state_id"],r["candidate_id"]] for r in rr]
    z,risk=predict(model,rr);prob=calibrated(model["calibrator"],z)
    support=support_predict(model,rr,model["bank"],model["radius"])
    good=np.zeros(len(rr),bool) if model["margin"] is None else material_mask((risk+model["margin"]).sum(axis=1),risk+model["margin"])&support
    native=pick(rows,raw,np.ones(len(rows),bool))
    def expand(v):
        a=np.zeros(len(rows),bool);a[idx]=v;return a
    choices={"emitted_v68":np.zeros(len(rows),bool),"raw_original_rank":pick(rows,raw,raw<0.),
        "native_top_without_qualification":native,"material_joint_oracle":pick(rows,Y.sum(axis=1),actual_material(Y)),
        "unconstrained_total_oracle":pick(rows,Y.sum(axis=1),Y.sum(axis=1)<-EPS),
        "shortlist_material_joint_oracle":expand(pick(rr,Y[idx].sum(axis=1),actual_material(Y[idx]))),
        "learned_probability_top_unconditional":expand(pick(rr,-prob,np.ones(len(rr),bool))),
        "uncalibrated_logit_top_diagnostic":expand(pick(rr,-z,np.ones(len(rr),bool))),
        "predicted_component_rank_unmargined_diagnostic":expand(pick(rr,risk.sum(axis=1),material_mask(risk.sum(axis=1),risk))),
        "learned_probability_cutoff":expand(pick(rr,-prob,support&(prob>model["probability_cutoff"]))),
        "learned_conservative_guard":expand(pick(rr,-prob,good&(prob>model["guard_cutoff"])))}
    result={k:choice_stats(rows,Y,v) for k,v in choices.items()}
    return {"states":len(state_groups(rows)),"pairs":len(rows),"shortlist_pairs":len(rr),
            "supported_pairs":int(support.sum()),"choices":result,
            "brier":float(macro(rr,(prob-y[idx])**2)),
            "uncalibrated_brier":float(macro(rr,(sigmoid(z)-y[idx])**2)),
            "calibrated_probability_constant":bool(np.ptp(prob)<=EPS),
            "component_mae":macro(rr,abs(risk-Y[idx])).tolist(),"zero_component_mae":macro(rr,abs(Y[idx])).tolist(),
            "details":[{"state_id":r["state_id"],"candidate_id":r["candidate_id"],"case":r["case"],"load":r["load"],
                        "native_rank":r["_native_rank"],"challenger":r["challenger"],"actual":Y[i].tolist(),
                        "proposed":{k:bool(v[i]) for k,v in choices.items()},
                        **({"probability":float(prob[j]),"uncalibrated_logit":float(z[j]),"risk":risk[j].tolist(),"supported":bool(support[j])}
                           if (j:=idx.index(i) if i in idx else None) is not None else {})} for i,r in enumerate(rows)]}


def freeze(dev,out):
    if any(r["split"]!="train" for r in dev):raise ValueError("freeze only development")
    best,grid=selection(dev)
    model=freeze_model(dev,best)
    model["train_sha256"]=canonical_hash(dev)
    model["features"]=[*BASE_NAMES,*RICH_STATE,*(k+"_delta" for k in RICH_DELTAS),*MENU_NAMES]
    model["room_features"]=list(ROOM_NAMES)
    model["ablations"]={}
    families={}
    for k in (1,2):
        for arch in ("prior","global","rooms"):
            label=f"native_top{k}_{arch}"
            entry=min([c for c in grid if c["shortlist"]==k and c["architecture"]==arch],key=selection_key)
            families[label]=entry
            if (k,arch)==(best["shortlist"],best["architecture"]):continue
            model["ablations"][label]=freeze_model(dev,entry)
    counts={}
    for source in sorted({r["_source"] for r in dev}):
        rr=[r for r in dev if r["_source"]==source]
        Y,_=labels(rr);good=actual_material(Y)
        counts[source]={"pairs":len(rr),"states":len(state_groups(rr)),
            "material_joint_pairs":int(good.sum()),"material_joint_states":len({r["state_id"] for r,v in zip(rr,good) if v}),
            "captured_native_top_material_states":int(sum(r["_native_rank"]==0 and v for r,v in zip(rr,good)))}
    development={"train_sha256":model["train_sha256"],"train_pairs":len(dev),"train_states":len(state_groups(dev)),
        "source_counts":counts,"source_counts_scope":"descriptive acquisition groups, not randomized population rates",
        "generated_fit_seeds":sorted({r["generator_seed"] for r in dev if r["scenario_source"]=="official_generated"}),
        "selected":best,"development_grid":grid,"family_selected":families}
    save(model,development,out)
    return model,development


def save(model,development,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"model.json").write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    (out/"development_report.json").write_text(json.dumps(development,indent=2,allow_nan=False)+"\n")


def run(prior,new,out,frozen=None):
    dev,hold=prepare_rows(prior,new)
    if not hold:raise ValueError("missing untouched random holdout")
    if frozen:
        model=json.loads((frozen/"model.json").read_text())
        development=json.loads((frozen/"development_report.json").read_text())
        if canonical_hash(dev)!=model["train_sha256"] or development["train_sha256"]!=model["train_sha256"]:
            raise ValueError("frozen development data mismatch")
    else:
        model,development=freeze(dev,out)
    layouts={r["layout"] for r in dev};cities={weather_city(r) for r in dev}
    held=evaluate(model,hold);guard=held["choices"]["learned_conservative_guard"]
    winners={r["layout"] for r,d in zip(hold,held["details"]) if d["proposed"]["learned_conservative_guard"] and actual_material(np.asarray([r["adv_10"]]))[0]}
    report={**development,"heldout":held,"heldout_state_count":len(state_groups(hold)),
        "fresh_sha256":hashlib.sha256(Path(new).read_bytes()).hexdigest(),
        "pilot_checks":{"nonzero_all_material_joint":guard["switches"]>0 and guard["nonqualifying_switches"]==0,
                        "material_wins_two_unseen_layouts":len(winners-layouts)>=2,
                        "mean_components_joint":guard["mean_components"][0]<-EPS and guard["mean_components"][1]<-EPS and guard["mean_components"][2]<=EPS,
                        "mean_total_better_than_raw":guard["mean_total"]<held["choices"]["raw_original_rank"]["mean_total"]-EPS,
                        "mean_total_better_than_v68":guard["mean_total"]<-EPS},
        "promotion":"not accepted: next opening and paired full policy not evaluated"}
    report["pilot_pass"]=all(report["pilot_checks"].values())
    label=f'native_top{model["shortlist"]}_{model["architecture"]}'
    report["frozen_ablations"]={label:held}
    report["frozen_ablations"].update({k:evaluate(v,hold) for k,v in model["ablations"].items()})
    report["cohorts"]={}
    for la in ("known","unseen"):
        for ci in ("known","unseen"):
            rr=[r for r in hold if (r["layout"] in layouts)==(la=="known") and (weather_city(r) in cities)==(ci=="known")]
            report["cohorts"][la+"_layout__"+ci+"_city"]=evaluate(model,rr) if rr else {"states":0,"status":"not evaluated"}
    report["by_load"]={m:evaluate(model,rr) if (rr:=[r for r in hold if r["load"]==m]) else {"states":0,"status":"not evaluated"}
                       for m in ("heat-only","cool-only","mixed")}
    report["by_scenario_source"]={s:evaluate(model,rr) if (rr:=[r for r in hold if r["scenario_source"]==s])
                                  else {"states":0,"status":"not evaluated"} for s in ("stock","official_generated")}
    report["generated_holdout_seeds"]=sorted({r["generator_seed"] for r in hold if r["scenario_source"]=="official_generated"})
    report["exact_native_best_retained"]={
        "heldout_states":len(state_groups(hold)),
        "retained":sum(bool(hold[g[0]]["_native_best_retained"]) for g in state_groups(hold)),
        "fresh_development_states":len(state_groups([r for r in dev if r["_source"]!="prior_random"])),
        "development_retained":len({r["state_id"] for r in dev if r["_source"]!="prior_random" and r["_native_best_retained"]})}
    # Document attempted zero-label cases from complete collector summary.
    summary=Path(new).parent/"capture_summary.json"
    if summary.exists():
        counts=json.loads(summary.read_text())
        report["planned_cases_without_pairs"]=[c for c,v in counts.items() if not v["pairs"]]
        with (HERE/"manifest.tsv").open() as manifest:
            expected={r["case"] for r in csv.DictReader(manifest,delimiter="\t")}
        newrows=read(new)
        if set(counts)!=expected or any(v["pairs"]!=sum(r["case"]==c for r in newrows) for c,v in counts.items()):
            raise ValueError("fresh capture summary count mismatch")
    save(model,development,out)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,default=HERE.parent/"campaign3/data/pairs.jsonl")
    p.add_argument("--data",type=Path,default=HERE/"data/pairs.jsonl")
    p.add_argument("--out",type=Path,default=HERE/"results")
    p.add_argument("--fit-only",action="store_true");p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    if a.fit_only:
        dev,_=prepare_rows(a.prior,a.data,True)
        m,r=freeze(dev,a.out);print("frozen",r["train_pairs"],r["train_states"],m["architecture"],m["shortlist"],m["probability_cutoff"],m["guard_cutoff"])
    else:
        r=run(a.prior,a.data,a.out,a.frozen)
        print({k:(v["switches"],v["material_joint_wins"],v["mean_total"]) for k,v in r["heldout"]["choices"].items()})
