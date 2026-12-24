"""Empirical correlated return distributions from nested layout/city residuals."""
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
sys.path.insert(0,str(HERE.parent/"campaign4"))
from train_qualifier import (read,validate_rows,state_groups,crossed_folds,actual_material,
    pick,score_delta,design4,room_matrix,normalizers,prepare,source_weights,macro,choice_stats,
    source_kind,canonical_hash,weather_city,time_interval,support_distance,
    BASE_NAMES,RICH_STATE,RICH_DELTAS,MENU_NAMES,ROOM_NAMES,EPS)

HORIZONS=(10,48,"opening")
RANDOM={"prior3_random","prior4_random","fresh_random"}
BANDWIDTHS=(.25,.5,1.,2.,None)  # None = source-balanced unweighted residuals.
ALPHAS=(10.,40.,160.)
WIDTH=4
OUT=3*len(HORIZONS)


def joint_signs(y):
    a=np.asarray(y,dtype=float)
    return (a[:,0]<-EPS)&(a[:,1]<-EPS)&(a[:,2]<=EPS)


def target_key(h):return f"adv_{h}"


def has(r,h):return target_key(h) in r


def lsource(r,h):return r["_label_sources"].get(str(h))


def hrows(rows,h):
    return [dict(r,_source=lsource(r,h)) for r in rows]


def check_target(r,h):
    a=np.asarray(r[target_key(h)],float)
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise ValueError("nonfinite or malformed measured target")
    if h=="opening":
        if (type(r.get("opening_tick")) is not int or type(r.get("opening_n_steps")) is not int
            or r["opening_tick"]<12 or r["opening_n_steps"]<max(48,r["opening_tick"]+12)):
            raise ValueError("opening label without verified followthrough")


def load_corpus(prior3,prior4,new,fit_only=False):
    old=[];by_ref={}
    for campaign,path in (("campaign3",prior3),("campaign4",prior4)):
        rows=[r for r in read(path) if r["split"]=="train"]
        validate_rows(rows)
        for r in rows:
            source="prior3_random" if campaign=="campaign3" else (
                "prior4_active" if source_kind(r)=="fresh_active" else "prior4_random")
            item=dict(r,_source=source,_campaign=campaign,
                      scenario_source=r.get("scenario_source","stock"),
                      _label_sources={"10":source})
            key=(campaign,r["state_id"],r["candidate_id"])
            if key in by_ref:raise ValueError("duplicate prior development key")
            by_ref[key]=item;old.append(item)
    fresh=read(new)
    validate_rows(fresh)
    if fit_only and any(r["split"]!="train" for r in fresh):raise ValueError("freeze refuses blind data")
    merged=0;other=[]
    for r in fresh:
        src=r["label_source"]
        for h in HORIZONS:
            if has(r,h):check_target(r,h)
        if not has(r,48):raise ValueError("new long data lacks measured 4-hour label")
        if src=="prior_short_outcome_selected":
            if r["split"]!="train":raise ValueError("selected audit cannot be blind")
            key=(r["source_campaign"],r["source_state_id"],r["source_candidate_id"])
            if key not in by_ref:raise ValueError("audit must reference exact prior development row")
            a=by_ref[key]
            if "_audit" in a:raise ValueError("duplicate long audit")
            if r["source_case"]!=a["case"]:raise ValueError("audit source case mismatch")
            parity=("layout","weather","date","reset_at","tick","ahu","incumbent","challenger",
                    "x","features","zone_count","zone_mask","zone_features","score_incumbent","score_challenger","adv_10")
            if any(r[k]!=a[k] for k in parity):
                raise ValueError("audit does not match causal prior state/short outcome")
            for h in (48,"opening"):
                if has(r,h):
                    a[target_key(h)]=r[target_key(h)]
                    a["_label_sources"][str(h)]="audit_selected"
            if has(r,"opening"):
                a["opening_tick"]=r["opening_tick"];a["opening_n_steps"]=r["opening_n_steps"]
            a["_audit"]={"case":r["case"],"state_id":r["state_id"],"selection_group":r["selection_group"],
                         "source_campaign":r["source_campaign"],"source_state_id":r["source_state_id"],
                         "source_candidate_id":r["source_candidate_id"]}
            merged+=1
        else:
            mapping={"prospective_random_development":("train","fresh_random"),
                     "prospective_blind_holdout":("holdout","blind_random")}
            if src not in mapping or mapping[src][0]!=r["split"]:raise ValueError("unknown label source/split")
            kind=mapping[src][1]
            other.append(dict(r,_source=kind,_campaign="campaign5",
                              _label_sources={str(h):kind for h in HORIZONS if has(r,h)}))
    rows=old+other
    validate_rows(rows)
    augmented=[]
    for g in state_groups(rows):
        rr=sorted([rows[i] for i in g],key=lambda q:(score_delta(q),q["candidate_id"]))
        d=np.array([score_delta(q) for q in rr])
        summary=[float(len(d)),float(d.min()),float(np.median(d)),float(d.max()),float(d.std()),
                 float(d[1]-d[0]) if len(d)>1 else 0.]
        for i,r in enumerate(rr):
            item=dict(r,_native_rank=i,_menu=summary+[i/max(1,len(rr)-1),float(d[i]-d[0])])
            item.pop("_cached_design",None);item.pop("_cached_room",None)
            item["_cached_design"]=design4(item).tolist();item["_cached_room"]=room_matrix(item).tolist()
            augmented.append(item)
    dev=[r for r in augmented if r["split"]=="train"]
    hold=[r for r in augmented if r["split"]=="holdout"]
    if hold:
        if {r["case"] for r in dev}&{r["case"] for r in hold}:raise ValueError("case overlap")
        if {r["weather"] for r in dev}&{r["weather"] for r in hold}:raise ValueError("weather strip overlap")
        seeds=lambda rr:{r["generator_seed"] for r in rr if r["scenario_source"]=="official_generated"}
        if seeds(dev)&seeds(hold):raise ValueError("generated seed overlap")
        layouts={r["layout"] for r in dev}
        with (HERE/"manifest.tsv").open() as f:
            known={r["case"] for r in csv.DictReader(f,delimiter="\t") if r["cohort"].startswith("known layout")}
        if {r["case"] for r in hold if r["layout"] in layouts}!=known&{r["case"] for r in hold}:
            raise ValueError("undeclared known-layout holdout")
        for a in dev:
            for b in hold:
                if weather_city(a)==weather_city(b):
                    a0,a1=time_interval(a,tuple(h for h in HORIZONS if has(a,h)))
                    b0,b1=time_interval(b,tuple(h for h in HORIZONS if has(b,h)))
                    if a0<=b1 and b0<=a1:raise ValueError("overlapping weather exposure")
    return dev,hold,{"prior_short_pairs":len(old),"merged_audit_rows":merged,
                     "fresh_development_rows":sum(r["split"]=="train" for r in other),
                     "blind_rows":len(hold)}


def targets(rows):
    Y=np.zeros((len(rows),OUT));W=np.zeros_like(Y);scale=np.ones(OUT);cap=np.zeros(OUT)
    available={str(h):any(has(r,h) for r in rows) for h in HORIZONS}
    nactive=sum(available.values())
    for k,h in enumerate(HORIZONS):
        idx=[i for i,r in enumerate(rows) if has(r,h)]
        if not idx:continue
        rr=hrows([rows[i] for i in idx],h)
        w=source_weights(rr);t=np.array([r[target_key(h)] for r in rr])
        s=np.sqrt(np.average(t*t,axis=0,weights=w));s[s<EPS]=1.
        j=slice(3*k,3*k+3);scale[j]=s;cap[j]=abs(t).max(axis=0)
        Y[idx,j]=t/s
        W[idx,j]=w[:,None]*(len(rows)/(nactive*3*w.sum()))
    return Y,W,scale,cap,available


def unpack(theta,cache):
    g=cache["x"].shape[1];d=cache["z"].shape[1]
    a=g*OUT;b=a+d*WIDTH;c=b+WIDTH
    return (theta[:a].reshape(g,OUT),theta[a:b].reshape(d,WIDTH),theta[b:c],
            theta[c:c+WIDTH*OUT].reshape(WIDTH,OUT),theta[c+WIDTH*OUT:].reshape(WIDTH,OUT))


def room_forward(theta,cache):
    Wg,Wr,br,Vm,Vl=unpack(theta,cache)
    x,z,owner,count=cache["x"],cache["z"],cache["owner"],cache["count"]
    H=np.tanh(z@Wr+br);e=np.exp(H)
    sm=np.zeros((len(x),WIDTH));se=np.zeros_like(sm)
    np.add.at(sm,owner,H);np.add.at(se,owner,e)
    mean=sm/count[:,None];lse=np.log(se/count[:,None])
    return x@Wg+mean@Vm+lse@Vl,(H,e,se,mean,lse,Vm,Vl)


def room_grad(cache,d,aux):
    H,e,se,mean,lse,Vm,Vl=aux
    x,z,owner,count=cache["x"],cache["z"],cache["owner"],cache["count"]
    dm=d@Vm.T;dl=d@Vl.T
    dz=(dm[owner]/count[owner,None]+dl[owner]*e/se[owner])*(1-H*H)
    return np.concatenate(((x.T@d).ravel(),(z.T@dz).ravel(),dz.sum(axis=0),
                           (mean.T@d).ravel(),(lse.T@d).ravel()))


def room_objective(theta,cache,Y,W,alpha):
    p,aux=room_forward(theta,cache);e=p-Y
    return float(.5*np.sum(W*e*e)+.5*alpha*(theta@theta)),room_grad(cache,W*e,aux)+alpha*theta


def fit(rows,arch,alpha):
    if not rows or any(r["split"]!="train" for r in rows):raise ValueError("fit requires development rows")
    m=normalizers(rows);cache=prepare(m,rows)
    Y,W,scale,cap,available=targets(rows)
    g=cache["x"].shape[1];d=cache["z"].shape[1]
    status="zero baseline";success=True
    if arch=="zero":theta=np.empty(0)
    elif arch=="global":
        X=cache["x"];co=np.zeros((g,OUT))
        for j in range(OUT):
            w=W[:,j]
            co[:,j]=np.linalg.solve(X.T@(w[:,None]*X)+alpha*np.eye(g),X.T@(w*Y[:,j]))
        theta=co.ravel();status="closed form weighted ridge"
    else:
        rng=np.random.default_rng(620487)
        theta=np.zeros(g*OUT+d*WIDTH+WIDTH+2*WIDTH*OUT)
        a=g*OUT;b=a+d*WIDTH
        theta[a:b]=rng.normal(0.,.1/np.sqrt(d),d*WIDTH)
        theta[b+WIDTH:]=rng.normal(0.,.1,2*WIDTH*OUT)
        res=minimize(lambda q:room_objective(q,cache,Y,W,alpha),theta,jac=True,method="L-BFGS-B",
                     options={"maxiter":120,"ftol":1e-10,"gtol":1e-7})
        if not np.isfinite(res.fun) or not np.isfinite(res.x).all():raise ValueError("nonfinite mean model")
        theta=res.x;status=str(res.message);success=bool(res.success)
    return dict(m,architecture=arch,alpha=alpha,parameters=theta.tolist(),
                target_scale=scale.tolist(),target_cap=cap.tolist(),available=available,
                optimizer_success=success,optimizer_status=status)


def predict(model,rows):
    cache=prepare(model,rows);theta=np.asarray(model["parameters"])
    if model["architecture"]=="zero":p=np.zeros((len(rows),OUT))
    elif model["architecture"]=="global":p=cache["x"]@theta.reshape(cache["x"].shape[1],OUT)
    else:p=room_forward(theta,cache)[0]
    cap=np.asarray(model["target_cap"]);p=np.clip(p*np.asarray(model["target_scale"]),-cap,cap)
    for k,h in enumerate(HORIZONS):
        if not model["available"][str(h)]:p[:,3*k:3*k+3]=np.nan
    return p


def radius_scale(entries):
    radius={};scale={}
    for load in sorted({r["load"] for r in entries}):
        rr=[r for r in entries if r["load"]==load]
        z=np.array([r["z"] for r in rr]);layouts=np.array([r["layout"] for r in rr])
        sq=np.sum(z*z,axis=1)
        dist=np.sqrt(np.maximum(0.,(sq[:,None]+sq[None,:]-2*z@z.T)/z.shape[1]))
        nearest=[];second=[]
        for i,l in enumerate(layouts):
            d=sorted(float(dist[i,layouts==q].min()) for q in set(layouts)-{l})
            if d:nearest.append(d[0])
            if len(d)>=2:second.append(d[1])
        if nearest:scale[load]=max(EPS,float(np.median(nearest)))
        if second:radius[load]=max(second)
    return radius,scale


def build_bank(rows,model,errors,h):
    # rows and errors are paired and contain random-source labels only.
    if not rows:return {"entries":[],"radius":{},"scale":{}}
    Z=prepare(model,rows)["support_z"]
    w=source_weights(hrows(rows,h))
    bank=[{"case":r["case"],"state_id":r["state_id"],"layout":r["layout"],"load":r["load"],
           "source":lsource(r,h),"z":z.tolist(),"error":np.asarray(e).tolist(),"weight":float(a)}
          for r,z,e,a in zip(rows,Z,errors,w)]
    radius,scale=radius_scale(bank)
    return {"entries":bank,"radius":radius,"scale":scale}


def distribution_set(bank,row,z,mean,factors):
    """Reuse distances and whole-vector outcomes across bandwidth candidates."""
    out={f:None for f in factors}
    entries=[r for r in bank["entries"] if r["load"]==row["load"]]
    if not entries or not np.isfinite(mean).all():return out
    d=np.sqrt(np.mean((np.array([r["z"] for r in entries])-z)**2,axis=1))
    layouts=np.array([r["layout"] for r in entries])
    nearest=sorted(float(d[layouts==l].min()) for l in set(layouts))
    radius=bank["radius"].get(row["load"])
    other=nearest[1] if len(nearest)>=2 else None
    supported=radius is not None and other is not None and other<=radius+EPS
    if supported:
        use=d<=radius+EPS
        entries=[r for r,v in zip(entries,use) if v];d=d[use]
    sample=mean+np.array([r["error"] for r in entries]);good=actual_material(sample)
    joint_gain=np.where(good,-sample.sum(axis=1),0.)
    base=np.log([r["weight"] for r in entries])
    _,state_ids=np.unique([r["state_id"] for r in entries],return_inverse=True)
    _,layout_ids=np.unique([r["layout"] for r in entries],return_inverse=True)
    for factor in factors:
        if factor is not None:
            scale=bank["scale"].get(row["load"])
            if scale is None:continue
            logw=base-.5*(d/(factor*scale))**2
        else:logw=base
        w=np.exp(logw-logw.max());w/=w.sum()
        def ess(ids):
            mass=np.bincount(ids,weights=w)
            return float(1/(mass@mass))
        out[factor]={"probability":float(w@good),"expected_joint_gain":float(w@joint_gain),
                     "all_vectors_joint":bool(good.all()),"supported":bool(supported),
                     "effective_states":ess(state_ids),"effective_layouts":ess(layout_ids),
                     "residual_pairs":len(entries)}
    return out


def distribution(bank,row,z,mean,factor):
    return distribution_set(bank,row,z,mean,(factor,))[factor]


def random_complete_indices(rows,h):
    idx=[]
    for g in state_groups(rows):
        if all(has(rows[i],h) and lsource(rows[i],h) in RANDOM for i in g):idx.extend(g)
    return idx


def nested_oof(rows,arch,alpha):
    folds=crossed_folds(rows);cache={};mean=np.full((len(rows),OUT),np.nan)
    results={(h,f):[None]*len(rows) for h in HORIZONS for f in BANDWIDTHS}
    coverage=[]
    for tr,va,meta in folds:
        train=[rows[i] for i in tr];val=[rows[i] for i in va]
        outer=fit(train,arch,alpha);pv=predict(outer,val);mean[va]=pv
        residuals={h:([],[]) for h in HORIZONS};inner_meta=[]
        cells=sorted({(rows[i]["layout"],weather_city(rows[i])) for i in tr
                      if any(has(rows[i],h) and lsource(rows[i],h) in RANDOM for h in HORIZONS)})
        for layout,city in cells:
            iv=[i for i in tr if rows[i]["layout"]==layout and weather_city(rows[i])==city
                and any(has(rows[i],h) and lsource(rows[i],h) in RANDOM for h in HORIZONS)]
            it=tuple(i for i in tr if rows[i]["layout"]!=layout and weather_city(rows[i])!=city)
            if not it or not iv:continue
            if it not in cache:cache[it]=fit([rows[i] for i in it],arch,alpha)
            pp=predict(cache[it],[rows[i] for i in iv])
            for j,i in enumerate(iv):
                r=rows[i]
                for k,h in enumerate(HORIZONS):
                    pred=pp[j,3*k:3*k+3]
                    if has(r,h) and lsource(r,h) in RANDOM and np.isfinite(pred).all():
                        residuals[h][0].append(r);residuals[h][1].append(np.asarray(r[target_key(h)])-pred)
            inner_meta.append({"validation_layout":layout,"validation_city":city,
                "fit_layouts":sorted({rows[i]["layout"] for i in it}),
                "fit_cities":sorted({weather_city(rows[i]) for i in it})})
        Z=prepare(outer,val)["support_z"]
        counts={}
        for k,h in enumerate(HORIZONS):
            br,be=residuals[h];bank=build_bank(br,outer,be,h)
            counts[str(h)]={"pairs":len(br),"states":len({r["state_id"] for r in br}),
                            "layouts":len({r["layout"] for r in br}),"radius":bank["radius"]}
            for j,i in enumerate(va):
                if not has(rows[i],h) or lsource(rows[i],h) not in RANDOM:continue
                estimates=distribution_set(bank,rows[i],Z[j],pv[j,3*k:3*k+3],BANDWIDTHS)
                for f,d in estimates.items():results[h,f][i]=d
        coverage.append(dict(meta,inner_folds=inner_meta,residual_bank_counts=counts))
    return mean,results,coverage


def cutoff(rows,Y,p,g,support,strict):
    thresholds=sorted(set([0.,1.,*p[support].tolist()]))
    candidates=[]
    for thr in thresholds:
        chosen=pick(rows,-g,support&(p>thr)&(g>EPS))
        stat=choice_stats(rows,Y,chosen)
        candidates.append({"threshold":float(thr),"stats":stat})
    valid=[c for c in candidates if c["stats"]["nonqualifying_switches"]==0 and
           c["stats"]["material_joint_wins"]>0 and len(c["stats"]["joint_layouts"])>=2]
    selected=max(valid,key=lambda c:(c["stats"]["mean_compliant_saving"],c["threshold"])) if valid else candidates[-1]
    chosen=pick(rows,-g,support&(p>selected["threshold"])&(g>EPS))
    selected["strict_subset"]=choice_stats(rows,Y,chosen&strict)
    return selected,candidates


def score_oof(rows,mean,dist,h,factor):
    k=HORIZONS.index(h);ids=random_complete_indices(rows,h)
    rr=hrows([rows[i] for i in ids],h)
    positive={rows[i]["state_id"] for i in ids if actual_material(np.asarray([rows[i][target_key(h)]]))[0]}
    positive_layouts={rows[i]["layout"] for i in ids if rows[i]["state_id"] in positive}
    # Complete-state coverage for fair candidate-choice comparison.
    covered=[]
    for g in state_groups(rr):
        jj=[ids[j] for j in g]
        if all(dist[h,factor][i] is not None for i in jj):covered.extend(jj)
    result={"horizon":h,"bandwidth":factor,"random_states":len(state_groups(rr)) if rr else 0,
            "positive_states":len(positive),"positive_layouts":sorted(positive_layouts),
            "covered_states":len({rows[i]["state_id"] for i in covered}),
            "covered_layouts":sorted({rows[i]["layout"] for i in covered})}
    mi=[i for i in ids if np.isfinite(mean[i,3*k:3*k+3]).all()]
    if mi:
        mr=hrows([rows[i] for i in mi],h);Y=np.array([r[target_key(h)] for r in mr])
        result["component_mae"]=macro(mr,abs(Y-mean[mi,3*k:3*k+3])).tolist()
        result["zero_mae"]=macro(mr,abs(Y)).tolist()
    else:result.update(component_mae=None,zero_mae=None)
    if not covered:
        return dict(result,brier=None,supported_states=0,calibration_eligible=False,
                    selected_cutoff={"threshold":1.,"stats":{"mean_compliant_saving":0.}},cutoff_candidates=[])
    rr=hrows([rows[i] for i in covered],h);Y=np.array([r[target_key(h)] for r in rr])
    d=[dist[h,factor][i] for i in covered]
    p=np.asarray([x["probability"] for x in d]);g=np.asarray([x["expected_joint_gain"] for x in d])
    support=np.asarray([x["supported"] for x in d],bool);strict=np.asarray([x["all_vectors_joint"] for x in d],bool)
    good=actual_material(Y)
    selected,grid=cutoff(rr,Y,p,g,support,strict)
    supported_layouts={r["layout"] for r,s in zip(rr,support) if s}
    support_states={r["state_id"] for r,s in zip(rr,support) if s}
    eligible=len(supported_layouts)>=2 and len(positive_layouts)>=2 and good.any() and (~good).any()
    if not eligible:
        selected=grid[-1]  # transparent evidence insufficiency; never force switch.
    return dict(result,brier=float(macro(rr,(p-good.astype(float))**2)),supported_states=len(support_states),
                supported_layouts=sorted(supported_layouts),calibration_eligible=bool(eligible),
                selected_cutoff=selected,cutoff_candidates=grid,
                mean_effective_states=float(macro(rr,[x["effective_states"] for x in d])),
                mean_effective_layouts=float(macro(rr,[x["effective_layouts"] for x in d])))


def bandwidth_key(c):
    return (-round(c["selected_cutoff"]["stats"]["mean_compliant_saving"],12),
            -c["covered_states"],  # do not reward dropping hard states
            float("inf") if c["brier"] is None else round(c["brier"],12),
            -float("inf") if c["bandwidth"] is None else -c["bandwidth"])


def select(dev):
    candidates=[];cache={}
    for arch,a in [("zero",None)]+[(m,a) for m in ("global","rooms") for a in ALPHAS]:
        mean,dist,folds=nested_oof(dev,arch,a)
        by_h={}
        for h in HORIZONS:
            grid=[score_oof(dev,mean,dist,h,f) for f in BANDWIDTHS]
            by_h[str(h)]={"selected":min(grid,key=bandwidth_key),"bandwidth_grid":grid}
        entry={"architecture":arch,"alpha":a,"horizons":by_h,"folds":folds}
        candidates.append(entry);cache[arch,a]=mean
    # Prefer the opening horizon only with adequate random OOF support and
    # actual positive evidence across layouts. Otherwise no long calibration claim.
    primary=next((str(h) for h in reversed(HORIZONS)
                  if any(c["horizons"][str(h)]["selected"]["calibration_eligible"] for c in candidates)),None)
    if primary is None:
        primary=next((str(h) for h in reversed(HORIZONS)
                      if any(c["horizons"][str(h)]["selected"]["brier"] is not None for c in candidates)),"10")
        # If no horizon has coverage sufficient to learn confidence, use the
        # broad short diagnostic for model choice rather than tiny long samples.
        if any(c["horizons"]["10"]["selected"]["brier"] is not None for c in candidates):primary="10"
    def key(c):
        q=c["horizons"][primary]["selected"];mae=q["component_mae"]
        return (*bandwidth_key(q)[:3],float("inf") if mae is None else sum(mae),
                {"zero":0,"global":1,"rooms":2}[c["architecture"]],
                -float("inf") if c["alpha"] is None else -c["alpha"])
    best=min(candidates,key=key)
    return best,candidates,primary,cache[best["architecture"],best["alpha"]]


def freeze(dev,out,merge_meta):
    if any(r["split"]!="train" for r in dev):raise ValueError("freeze refuses blind rows")
    best,grid,primary,oof=select(dev)
    model=fit(dev,best["architecture"],best["alpha"])
    banks={};heads={}
    for k,h in enumerate(HORIZONS):
        rr=[];err=[]
        for i,r in enumerate(dev):
            pred=oof[i,3*k:3*k+3]
            if has(r,h) and lsource(r,h) in RANDOM and np.isfinite(pred).all():
                rr.append(r);err.append(np.asarray(r[target_key(h)])-pred)
        banks[str(h)]=build_bank(rr,model,err,h)
        selected=best["horizons"][str(h)]["selected"]
        heads[str(h)]={"bandwidth":selected["bandwidth"],"cutoff":selected["selected_cutoff"]["threshold"],
                      "calibration_eligible":selected["calibration_eligible"]}
        if not selected["calibration_eligible"]:heads[str(h)]["cutoff"]=1.
    model.update(train_sha256=canonical_hash(dev),banks=banks,heads=heads,primary_selection_horizon=primary,
                 features=[*BASE_NAMES,*RICH_STATE,*(k+"_delta" for k in RICH_DELTAS),*MENU_NAMES],
                 room_features=list(ROOM_NAMES))
    audit=[]
    for r in dev:
        if "_audit" in r:
            audit.append(dict(r["_audit"],layout=r["layout"],weather=r["weather"],
                outcomes={str(h):r[target_key(h)] for h in HORIZONS if has(r,h)},
                joint_signs={str(h):bool(joint_signs(np.asarray([r[target_key(h)]]))[0]) for h in HORIZONS if has(r,h)},
                qualifies={str(h):bool(actual_material(np.asarray([r[target_key(h)]]))[0]) for h in HORIZONS if has(r,h)}))
    coverage={}
    for h in HORIZONS:
        rr=[r for r in dev if has(r,h)]
        coverage[str(h)]={"pairs":len(rr),"states":len({r["state_id"] for r in rr}),
            "source_counts":{s:{"pairs":sum(lsource(r,h)==s for r in rr),
                               "states":len({r["state_id"] for r in rr if lsource(r,h)==s})}
                             for s in sorted({lsource(r,h) for r in rr})},
            "random_residual_pairs":len(banks[str(h)]["entries"]),
            "random_residual_layouts":len({r["layout"] for r in banks[str(h)]["entries"]}),
            "support_radius":banks[str(h)]["radius"]}
    development={"train_sha256":model["train_sha256"],"train_pairs":len(dev),"train_states":len(state_groups(dev)),
                 "merge":merge_meta,"primary_selection_horizon":primary,
                 "selected":best,"development_grid":grid,"horizon_coverage":coverage,"persistence_audit":audit,
                 "persistence_audit_summary":{group:{str(h):{
                     "measured":sum(str(h) in r["qualifies"] for r in audit if r["selection_group"]==group),
                     "joint_signs":sum(r["joint_signs"].get(str(h),False) for r in audit if r["selection_group"]==group),
                     "material_joint":sum(r["qualifies"].get(str(h),False) for r in audit if r["selection_group"]==group)
                   } for h in HORIZONS} for group in sorted({r["selection_group"] for r in audit})}}
    save(model,development,out)
    return model,development


def save(model,development,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"model.json").write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    (out/"development_report.json").write_text(json.dumps(development,indent=2,allow_nan=False)+"\n")


def evaluate(model,rows,h):
    groups=state_groups(rows)
    complete=[g for g in groups if all(has(rows[i],h) for i in g)]
    rr=[rows[i] for g in complete for i in g]
    result={"total_states":len(groups),"complete_states":len(complete),"incomplete_states":len(groups)-len(complete),
            "labeled_pairs_all_states":sum(has(r,h) for r in rows)}
    if not rr:return dict(result,status="not evaluated: no complete labeled states")
    rr=hrows(rr,h);Y=np.array([r[target_key(h)] for r in rr]);t=Y.sum(axis=1)
    k=HORIZONS.index(h);mean=predict(model,rr)[:,3*k:3*k+3]
    Z=prepare(model,rr)["support_z"];cfg=model["heads"][str(h)]
    dist=[distribution(model["banks"][str(h)],r,z,m,cfg["bandwidth"]) for r,z,m in zip(rr,Z,mean)]
    p=np.asarray([d["probability"] if d is not None else -1. for d in dist])
    gain=np.asarray([d["expected_joint_gain"] if d is not None else 0. for d in dist])
    support=np.asarray([d is not None and d["supported"] for d in dist],bool)
    strict=np.asarray([d is not None and d["all_vectors_joint"] for d in dist],bool)
    raw=np.array([score_delta(r) for r in rr]);mt=np.nansum(mean,axis=1);valid=np.isfinite(mean).all(axis=1)
    chosen=pick(rr,-gain,support&(p>cfg["cutoff"])&(gain>EPS)) if cfg["calibration_eligible"] else np.zeros(len(rr),bool)
    options={"emitted_v68":np.zeros(len(rr),bool),"raw_original_rank":pick(rr,raw,raw<0.),
            "learned_mean_rank":pick(rr,mt,valid&(mt<-EPS)),
            "expected_joint_gain_ungated":pick(rr,-gain,gain>EPS),
            "learned_confidence_choice":chosen,"strict_empirical_guard":chosen&strict,
            "material_joint_oracle":pick(rr,t,actual_material(Y)),
            "joint_sign_oracle_diagnostic":pick(rr,t,joint_signs(Y)),
            "unconstrained_total_oracle":pick(rr,t,t<-EPS)}
    stats={n:choice_stats(rr,Y,v) for n,v in options.items()}
    dp=p>=0;good=actual_material(Y)
    result.update(pairs=len(rr),probability_pairs=int(dp.sum()),supported_pairs=int(support.sum()),
                  cutoff=cfg["cutoff"],calibration_eligible=cfg["calibration_eligible"],
                  choices=stats,mean_mae=macro([r for r,v in zip(rr,valid) if v],abs(mean[valid]-Y[valid])).tolist() if valid.any() else None,
                  zero_mae=macro(rr,abs(Y)).tolist(),
                  brier=float(macro([r for r,v in zip(rr,dp) if v],(p[dp]-good[dp].astype(float))**2)) if dp.any() else None,
                  details=[{"state_id":r["state_id"],"candidate_id":r["candidate_id"],"case":r["case"],
                    "load":r["load"],"actual":Y[i].tolist(),"mean":mean[i].tolist() if valid[i] else None,
                    "distribution":dist[i],"choices":{n:bool(v[i]) for n,v in options.items()}}
                    for i,r in enumerate(rr)])
    return result


def run(prior3,prior4,new,out,frozen=None):
    dev,hold,meta=load_corpus(prior3,prior4,new)
    if not hold:raise ValueError("no independent blind states")
    if frozen is not None:
        model=json.loads((frozen/"model.json").read_text())
        development=json.loads((frozen/"development_report.json").read_text())
        if canonical_hash(dev)!=model["train_sha256"] or development["train_sha256"]!=model["train_sha256"]:
            raise ValueError("frozen development signature mismatch")
    else:model,development=freeze(dev,out,meta)
    report={**development,"blind_pairs":len(hold),"blind_states":len(state_groups(hold)),
            "fresh_sha256":hashlib.sha256(Path(new).read_bytes()).hexdigest(),
            "heldout":{str(h):evaluate(model,hold,h) for h in HORIZONS},
            "promotion":"not accepted: full paired 8640-step policy and worst-room safety unverified"}
    layouts={r["layout"] for r in dev};cities={weather_city(r) for r in dev}
    report["cohorts"]={}
    for la in ("known","unseen"):
        for ci in ("known","unseen"):
            rr=[r for r in hold if (r["layout"] in layouts)==(la=="known") and (weather_city(r) in cities)==(ci=="known")]
            report["cohorts"][la+"_layout__"+ci+"_city"]={str(h):evaluate(model,rr,h) for h in HORIZONS} if rr else {"states":0,"status":"not evaluated"}
    opening=report["heldout"]["opening"]
    guard=opening.get("choices",{}).get("strict_empirical_guard")
    report["opening_pilot_checks"]={
        "random_calibration_evidence":model["heads"]["opening"]["calibration_eligible"],
        "nonzero_all_material_joint":bool(guard and guard["switches"]>0 and guard["nonqualifying_switches"]==0),
        "material_wins_two_unseen_layouts":bool(guard and len(set(guard["joint_layouts"])-layouts)>=2),
        "mean_cost_carbon_discomfort_joint":bool(guard and guard["mean_components"][0]<-EPS and
                                                 guard["mean_components"][1]<-EPS and guard["mean_components"][2]<=EPS)}
    report["opening_pilot_pass"]=all(report["opening_pilot_checks"].values())
    summary=Path(new).parent/"capture_summary.json"
    if summary.exists():
        counts=json.loads(summary.read_text())
        report["planned_cases_without_pairs"]=[c for c,v in counts.items() if not v["pairs"]]
        expected={r["case"] for r in csv.DictReader((HERE/"manifest.tsv").open(),delimiter="\t")}
        nr=read(new)
        if set(counts)!=expected or any(v["pairs"]!=sum(r["case"]==c for r in nr) for c,v in counts.items()):
            raise ValueError("capture summary mismatch")
    save(model,development,out)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior3",type=Path,default=HERE.parent/"campaign3/data/pairs.jsonl")
    p.add_argument("--prior4",type=Path,default=HERE.parent/"campaign4/data/pairs.jsonl")
    p.add_argument("--data",type=Path,default=HERE/"data/pairs.jsonl")
    p.add_argument("--out",type=Path,default=HERE/"results")
    p.add_argument("--fit-only",action="store_true");p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    if a.fit_only:
        dev,_,meta=load_corpus(a.prior3,a.prior4,a.data,True)
        m,r=freeze(dev,a.out,meta)
        print("frozen",len(dev),m["architecture"],m["alpha"],m["primary_selection_horizon"],m["heads"])
    else:
        r=run(a.prior3,a.prior4,a.data,a.out,a.frozen)
        for h,v in r["heldout"].items():
            print(h,v.get("status",v.get("choices",{})))
