"""Constrained listwise choice model with optional learned ragged-room pooling."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import scipy
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"campaign2"))
from train_listwise import (read,validate_rows,validate as validate_campaign2,crossed_folds,
    state_groups,state_weights,actual_material,state_stats,pick)
from train_residual import (EPS,BASE_NAMES,RICH_STATE,RICH_DELTAS,design,score_delta,
    canonical_hash,weather_city,time_interval,support_distance)

ALPHAS=(1.,10.,40.,160.)
WIDTH=4
STATE_FIELDS=("current_K","idle_K","gain","memory","sigma","target_low_K","target_high_K",
              "comfort_low_K","comfort_high_K","rollout_low_K","rollout_high_K","vacant_inferred",
              "area_weight","demand","lower_demand","safe_margin_K")
ACTION_FIELDS=("air","valve","damper")
CORNER_FIELDS=("next_K","free_next_K","net_heat_kw","reheat_kw","supply_K")
ROOM_NAMES=STATE_FIELDS+tuple(f"{k}_{n}" for k in ACTION_FIELDS for n in ("inc","delta"))+tuple(
    f"{k}_{n}_c{c}" for k in CORNER_FIELDS for c in range(2) for n in ("inc","delta"))


def room_matrix(row):
    """Same shared features for every real room; ignore masked padding."""
    f=row["zone_features"];mask=np.asarray(row["zone_mask"],dtype=bool)
    n=len(mask)
    if n==0 or mask.sum()!=row["zone_count"]:
        raise ValueError("invalid zone mask/count")
    expected=set(STATE_FIELDS)|{f"{k}_{n}" for k in ACTION_FIELDS for n in ("inc","alt")}|{
        f"{k}_{n}_c{c}" for k in CORNER_FIELDS for c in range(2) for n in ("inc","alt")}
    if set(f)!=expected:
        raise ValueError("unexpected room feature schema")
    def a(k):
        x=np.asarray(f[k],dtype=float)
        if x.shape!=(n,) or not np.isfinite(x[mask]).all():
            raise ValueError("invalid aligned room array")
        return x[mask]
    cols=[a(k) for k in STATE_FIELDS]
    for k in ACTION_FIELDS:
        b=a(k+"_inc");cols.extend((b,a(k+"_alt")-b))
    for k in CORNER_FIELDS:
        for c in range(2):
            b=a(f"{k}_inc_c{c}");cols.extend((b,a(f"{k}_alt_c{c}")-b))
    return np.column_stack(cols)


def panel_validate(rows,panel):
    if panel=="campaign2_diagnostic":
        return validate_campaign2(rows)
    validate_rows(rows)
    for r in rows:room_matrix(r)
    dev=[r for r in rows if r["split"]=="train"];hold=[r for r in rows if r["split"]=="holdout"]
    if not dev or not hold or {r["case"] for r in dev}&{r["case"] for r in hold}:
        raise ValueError("invalid case split")
    if {r["weather"] for r in dev}&{r["weather"] for r in hold}:
        raise ValueError("overlapping weather strips")
    layouts={r["layout"] for r in dev}
    with (HERE/"manifest.tsv").open() as f:
        known={r["case"] for r in csv.DictReader(f,delimiter="\t") if r["cohort"].startswith("known layout")}
    if {r["case"] for r in hold if r["layout"] in layouts}!=known&{r["case"] for r in hold}:
        raise ValueError("undeclared known-layout holdout")
    for a in dev:
        for b in hold:
            if weather_city(a)==weather_city(b):
                a0,a1=time_interval(a,(10,));b0,b1=time_interval(b,(10,))
                if a0<=b1 and b0<=a1:
                    raise ValueError("overlapping weather exposure")
    return dev,hold


def normalizers(rows,rooms):
    w=state_weights(rows)
    x=np.stack([design(r,True) for r in rows])
    mu=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w));sd[sd<EPS]=1.
    m={"global_mean":mu.tolist(),"global_scale":sd.tolist(),"rooms":rooms}
    if rooms:
        z=[room_matrix(r) for r in rows]
        rw=np.concatenate([np.full(len(q),w[i]/len(q)) for i,q in enumerate(z)])
        flat=np.concatenate(z)
        rmu=np.average(flat,axis=0,weights=rw)
        rsd=np.sqrt(np.average((flat-rmu)**2,axis=0,weights=rw));rsd[rsd<EPS]=1.
        m.update(room_mean=rmu.tolist(),room_scale=rsd.tolist())
    return m


def prepare(model,rows):
    global_z=(np.stack([design(r,True) for r in rows])-model["global_mean"])/model["global_scale"]
    x=np.column_stack((np.ones(len(rows)),global_z))
    if not model["rooms"]:
        return {"x":x,"support_z":global_z}
    room=[(room_matrix(r)-model["room_mean"])/model["room_scale"] for r in rows]
    count=np.asarray([len(z) for z in room]);owner=np.repeat(np.arange(len(rows)),count)
    z=np.concatenate(room)
    support=np.column_stack((global_z,np.stack([a.mean(axis=0) for a in room])))
    return {"x":x,"z":z,"owner":owner,"count":count,"support_z":support}


def targets(rows):
    y=np.array([r["adv_10"] for r in rows]);s=y.sum(axis=1);good=actual_material(y)
    states=state_groups(rows)
    target=[];saving=[];cases=[]
    for g in states:
        valid=[i for i in g if good[i]]
        i=min(valid,key=lambda j:(s[j],rows[j]["candidate_id"])) if valid else None
        target.append(i);saving.append(-s[i] if i is not None else 0.);cases.append(rows[g[0]]["case"])
    base=np.array([len(states)/(len(set(cases))*cases.count(c)) for c in cases])
    saving=np.asarray(saving)
    valid=saving>0.
    scale=float(np.average(saving[valid],weights=base[valid])) if valid.any() else 0.
    w=base*(1.+saving/scale) if scale>0. else base
    w*=len(states)/w.sum()
    return states,target,w


def ce_grad(logits,states,target,w):
    """State multinomial logits with explicit zero-logit incumbent."""
    loss=0.;gradient=np.zeros(len(logits));probs=np.zeros(len(logits));inc=np.zeros(len(states))
    for k,g in enumerate(states):
        vals=logits[g]
        high=max(0.,float(vals.max()))
        e=np.exp(vals-high);base=np.exp(-high);den=base+e.sum()
        probs[g]=e/den;inc[k]=base/den
        j=target[k]
        loss+=w[k]*(high+np.log(den)-(logits[j] if j is not None else 0.))
        gradient[g]=w[k]*probs[g]
        if j is not None:
            gradient[j]-=w[k]
    return float(loss),gradient,probs,inc


def fit_prior(rows,states,target,w):
    d=np.array([score_delta(r) for r in rows])
    scale=max(EPS,float(np.sqrt(np.average(d*d,weights=state_weights(rows)))))
    a=-d/scale
    def objective(q):
        loss,g,_,_=ce_grad(q[0]*a,states,target,w)
        return loss+.5*q[0]**2,np.array([float(g@a)+q[0]])
    res=minimize(objective,np.zeros(1),jac=True,method="L-BFGS-B",bounds=[(0.,None)],
                 options={"maxiter":120,"ftol":1e-10,"gtol":1e-8})
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise ValueError("nonfinite prior fit")
    return scale,float(res.x[0])


def parameter_count(cache,arch):
    g=cache["x"].shape[1]
    if arch=="prior":return 0
    if arch=="global":return g
    d=cache["z"].shape[1]
    return g+d*WIDTH+3*WIDTH


def forward(theta,cache,arch,offset):
    x=cache["x"];g=x.shape[1]
    if arch=="prior":
        return offset,None
    logits=offset+x@theta[:g]
    if arch=="global":
        return logits,None
    z=cache["z"];d=z.shape[1];owner=cache["owner"];count=cache["count"]
    W=theta[g:g+d*WIDTH].reshape(d,WIDTH)
    b=theta[g+d*WIDTH:g+(d+1)*WIDTH]
    vm=theta[g+(d+1)*WIDTH:g+(d+2)*WIDTH]
    vl=theta[g+(d+2)*WIDTH:g+(d+3)*WIDTH]
    H=np.tanh(z@W+b)
    summ=np.zeros((len(x),WIDTH));sume=np.zeros_like(summ)
    e=np.exp(H)
    np.add.at(summ,owner,H);np.add.at(sume,owner,e)
    mean=summ/count[:,None]
    lse=np.log(sume/count[:,None])
    return logits+mean@vm+lse@vl,(H,e,sume,mean,lse,vm,vl)


def backprop(theta,cache,arch,gradient,aux):
    x=cache["x"];g=x.shape[1]
    if arch=="prior":return np.empty(0)
    gb=x.T@gradient
    if arch=="global":return gb
    H,e,sume,mean,lse,vm,vl=aux
    owner=cache["owner"];count=cache["count"];z=cache["z"]
    dH=gradient[owner,None]*(vm/count[owner,None]+vl*e/sume[owner])
    dz=dH*(1.-H*H)
    return np.concatenate((gb,(z.T@dz).ravel(),dz.sum(axis=0),mean.T@gradient,lse.T@gradient))


def fit(rows,arch,alpha,rooms):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("listwise fit requires development only")
    m=normalizers(rows,rooms);cache=prepare(m,rows)
    states,target,w=targets(rows)
    scale,gamma=fit_prior(rows,states,target,w)
    offset=-np.array([score_delta(r) for r in rows])/scale*gamma
    n=parameter_count(cache,arch)
    theta=np.zeros(n);status="prior only";success=True
    if arch!="prior":
        if arch=="rooms":
            rng=np.random.default_rng(620487)
            g=cache["x"].shape[1];d=cache["z"].shape[1]
            theta[g:g+d*WIDTH]=rng.normal(0.,.1/np.sqrt(d),d*WIDTH)
            theta[g+(d+1)*WIDTH:]=rng.normal(0.,.1,2*WIDTH)
        def objective(q):
            logits,aux=forward(q,cache,arch,offset)
            loss,gl,_,_=ce_grad(logits,states,target,w)
            return loss+.5*alpha*(q@q),backprop(q,cache,arch,gl,aux)+alpha*q
        res=minimize(objective,theta,jac=True,method="L-BFGS-B",
                     options={"maxiter":120,"ftol":1e-10,"gtol":1e-7})
        if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
            raise ValueError("nonfinite listwise model fit")
        theta=res.x;status=str(res.message);success=bool(res.success)
    return dict(m,architecture=arch,alpha=alpha,native_scale=scale,native_coefficient=gamma,
                parameters=theta.tolist(),optimizer_status=status,optimizer_success=success)


def logits(model,rows):
    cache=prepare(model,rows)
    prior=-np.array([score_delta(r) for r in rows])/model["native_scale"]*model["native_coefficient"]
    return prior,forward(np.array(model["parameters"]),cache,model["architecture"],prior)[0]


def build_support(model,rows):
    Z=prepare(model,rows)["support_z"]
    bank=[{"layout":r["layout"],"load":r["load"],"z":z.tolist()} for r,z in zip(rows,Z)]
    radius={}
    for r,z in zip(rows,Z):
        d=support_distance(z,r["load"],bank,exclude_layout=r["layout"])
        if d is not None:radius[r["load"]]=max(radius.get(r["load"],0.),d)
    return bank,radius


def supported(model,rows,bank,radius):
    Z=prepare(model,rows)["support_z"]
    ret=[]
    for r,z in zip(rows,Z):
        d=support_distance(z,r["load"],bank);limit=radius.get(r["load"])
        ret.append(d is not None and limit is not None and d<=limit+EPS)
    return np.asarray(ret,dtype=bool)


def oof(rows,folds,arch,alpha,rooms,support_cache=None):
    out=np.empty(len(rows));prior=out.copy();support=np.zeros(len(rows),bool)
    for index,(tr,va,_) in enumerate(folds):
        train=[rows[i] for i in tr];val=[rows[i] for i in va]
        model=fit(train,arch,alpha,rooms)
        prior[va],out[va]=logits(model,val)
        # Support depends only on fold train feature normalization, not fitted logits.
        if support_cache is not None and index in support_cache:
            support[va]=support_cache[index]
        else:
            bank,radius=build_support(model,train)
            support[va]=supported(model,val,bank,radius)
            if support_cache is not None:support_cache[index]=support[va].copy()
    return prior,out,support


def oracle_accuracy(rows,logit,chosen=None):
    states,target,w=targets(rows)
    loss,_,prob,inc=ce_grad(logit,states,target,w)
    if chosen is None:
        chosen=pick(rows,-logit,logit>0.)
    correct=0
    for g,j in zip(states,target):
        selected=[i for i in g if chosen[i]]
        correct+=int((j is None and not selected) or (j is not None and selected==[j]))
    return {"correct_oracle_class_choices":correct,"states":len(states),
            "cost_weighted_oracle_nll":float(loss/w.sum())},prob,inc


def learn_cutoff(rows,logit,support):
    y=np.array([r["adv_10"] for r in rows])
    thresholds={0.}
    # Only each state's top supported margin changes the one-choice decision.
    top=[max(logit[i] for i in g if support[i]) for g in state_groups(rows)
         if any(support[i] for i in g)]
    if top:
        thresholds.update(float(x) for x in top)
        thresholds.add(float(np.nextafter(min(top),-np.inf)))
    records=[]
    for threshold in sorted(thresholds)+[None]:
        chosen=pick(rows,-logit,support&(logit>threshold)) if threshold is not None else np.zeros(len(rows),bool)
        stats=state_stats(rows,y,chosen)
        records.append({"threshold":threshold,"stats":stats})
    valid=[r for r in records if r["stats"]["nonqualifying_switches"]==0 and
           r["stats"]["material_joint_wins"]>0 and len(r["stats"]["joint_improvement_layouts"])>=2]
    selected=max(valid,key=lambda r:(r["stats"]["mean_compliant_saving"],r["threshold"])) if valid else records[-1]
    return selected,records


def select(rows,rooms):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("listwise selection requires development only")
    folds=crossed_folds(rows)
    designs=[("prior",None)]+[(arch,a) for arch in (("global","rooms") if rooms else ("global",)) for a in ALPHAS]
    entries=[];support_cache={}
    for arch,alpha in designs:
        _,p,support=oof(rows,folds,arch,alpha,rooms,support_cache)
        sel,grid=learn_cutoff(rows,p,support)
        accuracy,_,_=oracle_accuracy(rows,p)
        entries.append({"architecture":arch,"alpha":alpha,"selected_cutoff":sel,
                        "cutoff_candidates":grid,"oracle_accuracy":accuracy,"oof_supported_pairs":int(support.sum())})
    best=min(entries,key=selection_key)
    return best,entries,[f[2] for f in folds]


def selection_key(r):
    complexity={"prior":0,"global":1,"rooms":2}
    return (-round(r["selected_cutoff"]["stats"]["mean_compliant_saving"],12),
            round(r["oracle_accuracy"]["cost_weighted_oracle_nll"],12),complexity[r["architecture"]],
            -float("inf") if r["alpha"] is None else -r["alpha"])


def evaluate(rows,model,dev_layouts):
    y=np.array([r["adv_10"] for r in rows]);true=y.sum(axis=1);prior,p=logits(model,rows)
    support=supported(model,rows,model["bank"],model["support_radius"])
    t=model["cutoff"]
    options={"emitted_v68":np.zeros(len(rows),bool),
        "raw_original_rank":pick(rows,np.array([score_delta(r) for r in rows]),np.array([score_delta(r) for r in rows])<0.),
        "prior_argmax":pick(rows,-prior,prior>0.),
        "learned_argmax":pick(rows,-p,p>0.),
        "top_alternative_unconditional":pick(rows,-p,np.ones(len(rows),bool)),
        "learned_confidence_selection":pick(rows,-p,support&(p>t)) if t is not None else np.zeros(len(rows),bool),
        "material_joint_oracle":pick(rows,true,actual_material(y)),
        "unconstrained_total_oracle":pick(rows,true,true<-EPS)}
    stats={k:dict(state_stats(rows,y,v),**oracle_accuracy(rows,p,v)[0]) for k,v in options.items()}
    # All choices share the same model NLL; don't misinterpret it as ranking-specific error.
    for s in stats.values():s.pop("cost_weighted_oracle_nll",None)
    acc,prob,inc=oracle_accuracy(rows,p)
    final=stats["learned_confidence_selection"]
    checks={"nonzero_all_material_joint":final["switches"]>0 and final["nonqualifying_switches"]==0,
            "benefits_two_unseen_layouts":len(set(final["joint_improvement_layouts"])-set(dev_layouts))>=2,
            "mean_joint":final["mean_components"][0]<-EPS and final["mean_components"][1]<-EPS and final["mean_components"][2]<=EPS,
            "total_better_than_v68":final["mean_total"]<-EPS,
            "total_better_than_raw":final["mean_total"]<stats["raw_original_rank"]["mean_total"]-EPS}
    states=state_groups(rows);inc_by_row=np.empty(len(rows))
    for k,g in enumerate(states):inc_by_row[g]=inc[k]
    return {"states":len(states),"pairs":len(rows),"supported_pairs":int(support.sum()),
            "oracle_classification":acc,"choices":stats,"pilot_checks":checks,"pilot_pass":all(checks.values()),
            "pairs_detail":[{"state_id":r["state_id"],"candidate_id":r["candidate_id"],"case":r["case"],"load":r["load"],
                "challenger":r["challenger"],"incumbent":r["incumbent"],"logit":float(p[i]),"prior_logit":float(prior[i]),
                "choice_probability":float(prob[i]),"incumbent_probability":float(inc_by_row[i]),"actual":y[i].tolist(),
                "supported":bool(support[i]),"choices":{k:bool(v[i]) for k,v in options.items()}} for i,r in enumerate(rows)]}


def fit_dev(dev,rooms):
    validate_rows(dev)
    if any(r["split"]!="train" for r in dev):raise ValueError("freeze refuses holdout")
    best,grid,folds=select(dev,rooms)
    model=fit(dev,best["architecture"],best["alpha"],rooms)
    model["bank"],model["support_radius"]=build_support(model,dev)
    model["cutoff"]=best["selected_cutoff"]["threshold"]
    model["train_sha256"]=canonical_hash(dev)
    model["global_features"]=[*BASE_NAMES,*RICH_STATE,*(k+"_delta" for k in RICH_DELTAS)]
    model["room_features"]=list(ROOM_NAMES) if rooms else []
    # Freeze each family's development-selected ablation, independently of holdout.
    family_best={arch:min([r for r in grid if r["architecture"]==arch],key=selection_key)
                 for arch in sorted({r["architecture"] for r in grid})}
    model["architecture_ablations"]={}
    for arch,entry in family_best.items():
        if arch==model["architecture"]:
            continue
        alt=fit(dev,arch,entry["alpha"],rooms)
        alt["cutoff"]=entry["selected_cutoff"]["threshold"]
        for k in ("global_mean","global_scale","room_mean","room_scale"):
            if alt.get(k)!=model.get(k):
                raise ValueError("ablation feature normalization mismatch")
        model["architecture_ablations"][arch]=alt
    report={"train_sha256":model["train_sha256"],"train_pairs":len(dev),"train_states":len(state_groups(dev)),
            "software":{"numpy":np.__version__,"scipy":scipy.__version__},
            "train_cases":sorted({r["case"] for r in dev}),"selected":best,"development_grid":grid,
            "architecture_selected_on_development":family_best,"crossed_development_folds":folds}
    return model,report


def save(model,report,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"model.json").write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    (out/"development_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def run(data,out,panel,frozen=None):
    rows=read(data);dev,hold=panel_validate(rows,panel)
    if frozen:
        model=json.loads((frozen/"model.json").read_text())
        development=json.loads((frozen/"development_report.json").read_text())
        if canonical_hash(dev)!=model["train_sha256"] or development["train_sha256"]!=model["train_sha256"]:
            raise ValueError("frozen development signature mismatch")
    else:
        model,development=fit_dev(dev,panel=="fresh")
    layouts={r["layout"] for r in dev};cities={weather_city(r) for r in dev}
    report={**development,"evidence":("fresh locked campaign3" if panel=="fresh" else "campaign2 inspected descriptive diagnostic"),
            "data_sha256":hashlib.sha256(Path(data).read_bytes()).hexdigest(),
            "holdout_pairs":len(hold),"holdout_states":len(state_groups(hold)),
            "holdout_cases":sorted({r["case"] for r in hold}),"heldout":evaluate(hold,model,layouts),
            "promotion":"not accepted: next-opening and 8640-step policy unverified"}
    report["architecture_ablations_heldout"]={model["architecture"]:report["heldout"]}
    for arch,alt in model["architecture_ablations"].items():
        diagnostic=dict(alt,bank=model["bank"],support_radius=model["support_radius"])
        report["architecture_ablations_heldout"][arch]=evaluate(hold,diagnostic,layouts)
    report["cohorts"]={}
    for lay in ("known","unseen"):
        for city in ("known","unseen"):
            rr=[r for r in hold if (r["layout"] in layouts)==(lay=="known") and (weather_city(r) in cities)==(city=="known")]
            report["cohorts"][lay+"_layout__"+city+"_city"]=evaluate(rr,model,layouts) if rr else {"states":0,"status":"not evaluated"}
    report["by_load"]={m:evaluate(rr,model,layouts) if (rr:=[r for r in hold if r["load"]==m]) else {"states":0,"status":"not evaluated"}
                       for m in ("heat-only","cool-only","mixed")}
    summary=Path(data).parent/"capture_summary.json"
    if summary.exists():
        r=json.loads(summary.read_text())
        report["planned_cases_without_pairs"]=[c for c,v in r.items() if not v["pairs"]]
        with ((HERE if panel=="fresh" else HERE.parent/"campaign2")/"manifest.tsv").open() as manifest:
            expected={v["case"] for v in csv.DictReader(manifest,delimiter="\t")}
        if set(r)!=expected or any(v["pairs"]!=sum(row["case"]==c for row in rows) for c,v in r.items()):
            raise ValueError("capture summary count mismatch")
    save(model,development,out)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("fresh","campaign2_diagnostic"),default="fresh")
    p.add_argument("--data",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--fit-only",action="store_true");p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    data=a.data or (HERE/"data/pairs.jsonl" if a.panel=="fresh" else HERE.parent/"campaign2/data/pairs.jsonl")
    out=a.out or HERE/"results"/a.panel
    if a.fit_only:
        m,r=fit_dev(read(data),a.panel=="fresh");save(m,r,out)
        print("frozen",r["train_pairs"],r["train_states"],m["architecture"],m["alpha"],m["cutoff"])
    else:
        r=run(data,out,a.panel,a.frozen)
        print("selected",r["selected"]["architecture"],r["selected"]["alpha"],r["selected"]["selected_cutoff"]["threshold"])
        print({k:(s["switches"],s["material_joint_wins"],s["mean_total"]) for k,s in r["heldout"]["choices"].items()})
