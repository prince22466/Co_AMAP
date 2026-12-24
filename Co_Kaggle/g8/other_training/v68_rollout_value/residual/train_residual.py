"""Fit a shared, train-only calibrated residual over V68 native candidate scores."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
EPS = 1e-12
MATERIAL = .001
# Predeclared model selection, not hand-fitted control parameters. None = prior only.
ALPHAS = (10., 40., 160., 640., None)
COMPONENT_ALPHAS = ALPHAS[:-1]
KEY = ("case", "layout", "weather", "date", "tick", "incumbent", "challenger")
BASE_NAMES = (
    "outdoor_scaled", "hot_margin_scaled", "free_drift_scaled", "cool_demand_scaled",
    "requested_sat_delta_scaled", "delivered_sat_delta_scaled", "log_flow_ratio_scaled",
    "incumbent_sat_grid", "challenger_sat_grid", "native_score_incumbent",
    "native_score_delta", "native_relative_score_delta",
)
# Broad collector captures these causal estimated state and command fields.
RICH_STATE = (
    "return_K", "lower_margin_K", "max_heat_demand", "mean_gain", "mean_memory",
    "mean_sigma", "zone_count", "occupied_zone_fraction", "hour_sin", "hour_cos",
    "hour_valid", "ctx_now", "ctx_soon", "ctx_people", "people_valid", "ctx_tank",
    "tank_valid", "end_steps", "w_elec0", "w_gas0", "reference_valid",
)
RICH_DELTAS = ("operating", "terminal", "run0", "recirc", "peak", "valve", "air")


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def canonical_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def rowkey(row, panel):
    return tuple(row[k] for k in KEY + (() if panel == "archive" else ("ahu",)))


def score_delta(row):
    d = float(row["score_challenger"])-float(row["score_incumbent"])
    if not np.isfinite(d):
        raise ValueError("nonfinite original score delta")
    return d


def join(rows, scores, panel):
    """Match replayed scores to every archived or prospective pair, without labels in scores."""
    index = {rowkey(r, panel): r for r in scores}
    if len(index) != len(scores) or set(index) != {rowkey(r, panel) for r in rows} or len(index) != len(rows):
        raise ValueError("missing, extra, or duplicate score pairs")
    out = []
    for r in rows:
        s = index[rowkey(r, panel)]
        if not np.array_equal(r["x"], s["x"]):
            raise ValueError("native score feature join does not match labels")
        out.append(dict(r, score_incumbent=s["score_incumbent"], score_challenger=s["score_challenger"]))
    return out


def design(row, rich):
    x = np.asarray(row["x"], dtype=float)
    if x.shape != (7,) or not np.isfinite(x).all():
        raise ValueError("expected finite seven-entry context vector")
    inc, alt = float(row["score_incumbent"]), float(row["score_challenger"])
    d = score_delta(row)
    v = [*x, float(row["incumbent"].startswith("sat_")),
         float(row["challenger"].startswith("sat_")), inc, d,
         d/max(EPS, abs(inc)+abs(alt))]
    if rich:
        f = row["features"]
        if f["predicted_inc"] != inc or f["predicted_alt"] != alt:
            raise ValueError("native predicted-score feature mismatch")
        v += [float(f[k]) for k in RICH_STATE]
        v += [float(f[k+"_alt"])-float(f[k+"_inc"]) for k in RICH_DELTAS]
    arr = np.asarray(v, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite predictor input")
    return arr


def weather_city(r):
    return r["weather"].rsplit("_", 1)[0]


def time_interval(r, horizons):
    date = datetime.strptime(r["date"], "%Y-%m-%d")
    if "reset_at" in r:
        start = datetime.strptime(r["reset_at"], "%Y-%m-%d %H:%M")
        if start.date() != date.date():
            raise ValueError("reset date mismatch")
        latest = start
    else:
        start, latest = date, date+timedelta(days=1)
    n = max(r["opening_n_steps"] if h == "opening" else h for h in horizons)
    return start, latest+timedelta(minutes=5*(r["tick"]+n+1))


def split_validate(rows, panel, horizons, known_layout_cases, rich):
    if not rows or len({rowkey(r,panel) for r in rows}) != len(rows):
        raise ValueError("empty or duplicate pair dataset")
    cases = {}
    for r in rows:
        if r["split"] not in ("train", "holdout"):
            raise ValueError("invalid split")
        if type(r["tick"]) is not int or r["tick"] < 0:
            raise ValueError("invalid tick")
        meta = tuple(r[k] for k in ("split","layout","weather","date"))
        if cases.setdefault(r["case"], meta) != meta:
            raise ValueError("mixed case metadata")
        design(r, rich)
        for h in horizons:
            y = np.asarray(r[f"adv_{h}"], dtype=float)
            if y.shape != (3,) or not np.isfinite(y).all():
                raise ValueError("bad measured target")
            if h == "opening" and (r["opening_tick"] < 12 or r["opening_n_steps"] < max(48,r["opening_tick"]+12)):
                raise ValueError("unverified opening")
    dev = [r for r in rows if r["split"] == "train"]
    hold = [r for r in rows if r["split"] == "holdout"]
    if not dev or not hold or {r["case"] for r in dev} & {r["case"] for r in hold}:
        raise ValueError("invalid case split")
    if {r["weather"] for r in dev} & {r["weather"] for r in hold}:
        raise ValueError("weather strip overlap")
    layouts = {r["layout"] for r in dev}
    known = {r["case"] for r in hold if r["layout"] in layouts}
    if known != set(known_layout_cases) & {r["case"] for r in hold}:
        raise ValueError("undeclared known-layout holdout")
    for a in dev:
        for b in hold:
            if weather_city(a) == weather_city(b):
                a0,a1 = time_interval(a,horizons)
                b0,b1 = time_interval(b,horizons)
                if a0 <= b1 and b0 <= a1:
                    raise ValueError("overlapping same-city weather exposure")
    return dev, hold


def macro(rows, values):
    arr = np.asarray(values, dtype=float)
    return np.mean([arr[[r["case"]==c for r in rows]].mean(axis=0)
                    for c in sorted({r["case"] for r in rows})], axis=0)


def weights(rows):
    counts = {c: sum(r["case"]==c for r in rows) for c in {r["case"] for r in rows}}
    return np.array([len(rows)/(len(counts)*counts[r["case"]]) for r in rows])


def groups(rows):
    """Connected groups of scenario-days sharing building layout OR weather city."""
    by_case = {r["case"]: (r["layout"], weather_city(r)) for r in rows}
    left = set(by_case)
    folds = []
    while left:
        group = {min(left)}
        while True:
            update = {c for c in left if any(
                by_case[c][0] == by_case[g][0] or by_case[c][1] == by_case[g][1] for g in group)}
            if update <= group:
                break
            group |= update
        left -= group
        folds.append(sorted(group))
    return folds


def fit_prior(rows,h):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("prior fit requires development rows")
    d = np.array([score_delta(r) for r in rows])
    y = np.array([sum(r[f"adv_{h}"]) for r in rows])
    denominator = float(macro(rows,d*d))
    if denominator == 0:
        return 0.
    return max(0., float(macro(rows,d*y)/denominator))


def ridge(z,y,w,alpha):
    shape = (z.shape[1],)+y.shape[1:]
    if alpha is None:
        return np.zeros(shape)
    # Penalize intercept too: shrink toward prior (residual) or zero (risk).
    a = z.T@(w[:,None]*z)+alpha*np.eye(z.shape[1])
    weighted = y*w if y.ndim==1 else y*w[:,None]
    return np.linalg.solve(a,z.T@weighted)


def fit_core(rows,h,rich,res_alpha,comp_alpha):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("fit on development rows only")
    x = np.stack([design(r,rich) for r in rows])
    y = np.array([r[f"adv_{h}"] for r in rows])
    w = weights(rows)
    mu = np.average(x,axis=0,weights=w)
    sd = np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
    sd[sd<EPS]=1.
    z = np.column_stack((np.ones(len(rows)),(x-mu)/sd))
    prior = fit_prior(rows,h)
    resid = y.sum(axis=1)-prior*np.array([score_delta(r) for r in rows])
    return {"rich":rich, "mean":mu.tolist(),"scale":sd.tolist(),"prior_scale":prior,
            "residual_alpha":res_alpha,"component_alpha":comp_alpha,
            "residual_coef":ridge(z,resid,w,res_alpha).tolist(),
            "component_coef":ridge(z,y,w,comp_alpha).tolist(),
            "residual_cap":float(abs(resid).max()),
            "component_cap":abs(y).max(axis=0).tolist()}


def predict(model,rows):
    x = np.stack([design(r,model["rich"]) for r in rows])
    z = np.column_stack((np.ones(len(rows)),(x-model["mean"])/model["scale"]))
    prior = model["prior_scale"]*np.array([score_delta(r) for r in rows])
    correction = np.clip(z@np.asarray(model["residual_coef"]),-model["residual_cap"],model["residual_cap"])
    cap = np.array(model["component_cap"])
    risk = np.clip(z@np.asarray(model["component_coef"]),-cap,cap)
    return prior,prior+correction,risk


def oof(rows,h,rich,folds,res_alpha,comp_alpha):
    result = np.empty((len(rows),4))
    for group in folds:
        train = [r for r in rows if r["case"] not in group]
        test_idx = [i for i,r in enumerate(rows) if r["case"] in group]
        model = fit_core(train,h,rich,res_alpha,comp_alpha)
        _,total,risk = predict(model,[rows[i] for i in test_idx])
        result[test_idx] = np.column_stack((total,risk))
    return result


def selection(rows,h,rich):
    if not rows or any(r["split"]!="train" for r in rows):
        raise ValueError("selection requires development rows")
    folds=groups(rows)
    if len(folds)<2:
        return None,COMPONENT_ALPHAS[-1],None,{"folds":folds,"status":"one independent group: prior-only"}
    y=np.array([r[f"adv_{h}"] for r in rows])
    total=y.sum(axis=1)
    residual_choices=[]
    for a in ALPHAS:
        p = oof(rows,h,rich,folds,a,COMPONENT_ALPHAS[-1])[:,0]
        loss = np.where(p < -EPS,total,0.)
        residual_choices.append({"alpha":a,
            "regret":float(macro(rows,loss-np.minimum(0.,total))),
            "mae":float(macro(rows,abs(p-total)))})
    # Deterministic tie break favors stronger shrinkage. Do not select on holdout.
    best=min(residual_choices,key=lambda c:(round(c["regret"],12), round(c["mae"],12),
                         -float("inf") if c["alpha"] is None else -c["alpha"]))
    baseline=macro(rows,abs(y))
    component_choices=[]
    for a in COMPONENT_ALPHAS:
        c=oof(rows,h,rich,folds,best["alpha"],a)[:,1:]
        mae=macro(rows,abs(c-y))
        component_choices.append({"alpha":a,"mae":mae.tolist(),
            "relative_mae":float(np.mean(mae/np.maximum(baseline,EPS)))})
    risk=min(component_choices,key=lambda c:(round(c["relative_mae"],12),-c["alpha"]))
    result=oof(rows,h,rich,folds,best["alpha"],risk["alpha"])
    return best["alpha"],risk["alpha"],result,{
        "folds":folds,"residual_candidates":residual_choices,"component_candidates":component_choices,
        "residual_selected":best["alpha"],"component_selected":risk["alpha"]}


def support_distance(vector,load,bank,exclude_layout=None):
    """Second closest distinct layout in the same thermal regime, not row count."""
    distances={}
    for r in bank:
        if r["load"]!=load or r["layout"]==exclude_layout:
            continue
        d=float(np.sqrt(np.mean((vector-r["z"])**2)))
        distances[r["layout"]]=min(distances.get(r["layout"],float("inf")),d)
    if len(distances)<2:
        return None
    return sorted(distances.values())[1]


def calibrate_gate(rows,h,model,folds,pred):
    # No claimed confidence interval: worst optimistic train-only held-group error.
    # Require independent groups before using this exploratory guard.
    if pred is None or len(folds)<3:
        return {"status":"abstain: insufficient independent development groups","support_radius":{}}
    y=np.array([r[f"adv_{h}"] for r in rows])
    y=np.column_stack((y.sum(axis=1),y))
    margin=np.maximum(0.,(y-pred).max(axis=0))
    x=np.stack([design(r,model["rich"]) for r in rows])
    z=(x-model["mean"])/model["scale"]
    bank=[{"layout":r["layout"],"load":r["load"],"z":a.tolist()} for a,r in zip(z,rows)]
    radius={}
    for a,r in zip(z,rows):
        d=support_distance(a,r["load"],bank,exclude_layout=r["layout"])
        if d is not None:
            radius[r["load"]]=max(radius.get(r["load"],0.),d)
    return {"status":"exploratory train-only guard; not calibrated safety guarantee",
            "support_radius":radius,"bank":bank,"optimistic_error_margin":margin.tolist()}


def gate_vote(model,rows,total,risk):
    g=model["gate"]
    supports=np.zeros(len(rows),dtype=bool)
    choose=supports.copy()
    if "optimistic_error_margin" not in g:
        return supports,choose
    for i,r in enumerate(rows):
        z=(design(r,model["rich"])-model["mean"])/model["scale"]
        d=support_distance(z,r["load"],g["bank"])
        radius=g["support_radius"].get(r["load"])
        supports[i]=d is not None and radius is not None and d<=radius+EPS
    upper=np.column_stack((total,risk))+np.array(g["optimistic_error_margin"])
    choose=supports & (upper[:,0]<=-MATERIAL) & (upper[:,1]<-EPS) & (upper[:,2]<-EPS) & (upper[:,3]<=EPS)
    return supports,choose


def joint(y):
    return (y[:,0]<-EPS)&(y[:,1]<-EPS)&(y[:,2]<=EPS)


def metrics(rows,y,choose):
    t=y.sum(axis=1)
    chosen=np.where(choose[:,None],y,0.)
    loss=chosen.sum(axis=1)
    regret=loss-np.minimum(0.,t)
    return {"switches":int(choose.sum()),"correct_min_loss_choices":int((regret<=EPS).sum()),
            "total_wins":int((choose&(t<-EPS)).sum()),"total_losses":int((choose&(t>EPS)).sum()),
            "joint_wins":int((choose&joint(y)).sum()),
            "material_joint_wins":int((choose&joint(y)&(t<=-MATERIAL)).sum()),
            "discomfort_regressions":int((choose&(y[:,2]>EPS)).sum()),
            "mean_component_change":macro(rows,chosen).tolist(),
            "mean_total_change":float(macro(rows,loss)),
            "mean_pair_oracle_regret":float(macro(rows,regret))}


def evaluate(rows,h,model,dev_layouts):
    y=np.array([r[f"adv_{h}"] for r in rows])
    total=y.sum(axis=1)
    raw=np.array([score_delta(r) for r in rows])
    prior,pred,risk=predict(model,rows)
    support,gated=gate_vote(model,rows,pred,risk)
    options={"emitted_v68":np.zeros(len(rows),dtype=bool),"raw_original_rank":raw<0.,
             "calibrated_prior_rank":prior<-EPS,"residual_rank":pred<-EPS,
             "residual_with_learned_guard":gated,"unconstrained_oracle":total<-EPS,
             "material_joint_oracle":joint(y)&(total<=-MATERIAL)}
    scores={name:metrics(rows,y,m) for name,m in options.items()}
    new_winning_layouts=[]
    for layout in sorted({r["layout"] for r in rows}-set(dev_layouts)):
        sel=np.array([r["layout"]==layout for r in rows])
        rr=[r for r,s in zip(rows,sel) if s]
        delta=total*(options["residual_rank"].astype(float)-options["raw_original_rank"].astype(float))
        if float(macro(rr,delta[sel])) < -EPS:
            new_winning_layouts.append(layout)
    gate_wins={r["layout"] for r,chosen,ok in zip(rows,gated,joint(y)&(total<=-MATERIAL))
               if chosen and ok and r["layout"] not in dev_layouts}
    s=scores["residual_rank"]
    checks={
        "rank_beats_raw_original_regret":s["mean_pair_oracle_regret"] < scores["raw_original_rank"]["mean_pair_oracle_regret"]-EPS,
        "rank_beats_calibrated_prior_regret":s["mean_pair_oracle_regret"] < scores["calibrated_prior_rank"]["mean_pair_oracle_regret"]-EPS,
        "rank_beats_v68_no_change_regret":s["mean_pair_oracle_regret"] < scores["emitted_v68"]["mean_pair_oracle_regret"]-EPS,
        "rank_benefits_two_unseen_layouts":len(new_winning_layouts)>=2,
        "positive_gated_switches_all_material_joint":gated.any() and scores["residual_with_learned_guard"]["material_joint_wins"]==int(gated.sum()),
        "gated_benefits_two_unseen_layouts":len(gate_wins)>=2,
    }
    checks={k:bool(v) for k,v in checks.items()}
    return {"n":len(rows),"supported":int(support.sum()),
            "total_mae":{"zero":float(macro(rows,abs(total))),"prior":float(macro(rows,abs(prior-total))),
                         "residual":float(macro(rows,abs(pred-total)))},
            "component_mae":{"zero":macro(rows,abs(y)).tolist(),"direct_risk_heads":macro(rows,abs(risk-y)).tolist()},
            "strict_sign_agreement":{"raw_original":int((np.sign(raw)==np.sign(total)).sum()),
                                     "calibrated_prior":int((np.sign(prior)==np.sign(total)).sum()),
                                     "residual":int((np.sign(pred)==np.sign(total)).sum())},
            "choices":scores,"unseen_layouts_with_rank_gain":new_winning_layouts,
            "unseen_layouts_with_gated_material_win":sorted(gate_wins),"checks":checks,
            "rank_transfer_pass":all(checks[k] for k in checks if k.startswith("rank_")),
            "gated_pilot_pass":all(checks[k] for k in checks if k.startswith(("positive_gated","gated_"))),
            "pairs":[{"case":r["case"],"tick":r["tick"],"layout":r["layout"],"weather":r["weather"],
                      "load":r["load"],"incumbent":r["incumbent"],"challenger":r["challenger"],
                      "native_delta":float(raw[i]),"prior":float(prior[i]),"residual":float(pred[i]),
                      "risk":risk[i].tolist(),"measured":y[i].tolist(),"supported":bool(support[i]),
                      "choices":{k:bool(m[i]) for k,m in options.items()}} for i,r in enumerate(rows)]}


def train_panel(data,scores,out,panel):
    rows=read(data)
    if panel=="fresh":
        rich=True; horizons=(10,); known=("rk2",)
        evidence="fresh prospective short first-action pairs; no next-opening labels"
        if scores is not None:
            raise ValueError("fresh scores are embedded; no second score file")
    else:
        rows=join(rows,read(scores),panel)
        rich=False
        if panel=="archive":
            horizons=(10,48); known=()
            evidence="historical reused holdout; original score reconstruction matched observed historical features, not original raw logs"
        elif panel=="prospective":
            horizons=(10,48,"opening"); known=("ks1",)
            evidence="previously inspected prospective exact native-score and incumbent-outcome replay"
        else:
            raise ValueError("unknown panel")
    dev,hold=split_validate(rows,panel,horizons,known,rich)
    if panel=="archive" and (len(dev),len(hold))!=(32,32):
        raise ValueError("incomplete archive")
    if panel=="prospective" and (len(dev),len(hold))!=(9,8):
        raise ValueError("incomplete prospective panel")
    model={"panel":panel,"training_sha256":canonical_hash(dev),"heads":{},
           "features":[*BASE_NAMES,*((*RICH_STATE,*(k+"_delta" for k in RICH_DELTAS)) if rich else ())]}
    report={"panel":panel,"evidence":evidence,"train_pairs":len(dev),"heldout_pairs":len(hold),
            "train_cases":sorted({r["case"] for r in dev}),"holdout_cases":sorted({r["case"] for r in hold}),
            "train_groups":groups(dev),"horizons":{},"promotion":"not accepted",
            "full_8640_step_policy":"not evaluated","worst_room_and_rebound":"not verified"}
    if panel=="fresh":
        summary_path=Path(data).parent/"capture_summary.json"
        if summary_path.exists():
            capture=json.loads(summary_path.read_text())
            counts={c:sum(r["case"]==c for r in rows) for c in capture}
            if set(counts) != set(capture) or not {r["case"] for r in rows} <= set(capture) or any(
                counts[c]!=capture[c]["pairs"] for c in capture):
                raise ValueError("fresh capture summary does not match data")
            report["planned_case_counts"]=counts
            report["planned_cases_without_pairs"]=[c for c,n in counts.items() if not n]
        report["actual_load_counts"]={split:{load:sum(r["load"]==load for r in rr)
                 for load in ("heat-only","cool-only","mixed")} for split,rr in (("train",dev),("holdout",hold))}
        report["mixed_scope"]="not evaluated in main panel unless both splits contain actual mixed rows"
    for h in horizons:
        a,b,p,cv=selection(dev,h,rich)
        head=fit_core(dev,h,rich,a,b)
        head["gate"]=calibrate_gate(dev,h,head,cv["folds"],p)
        model["heads"][str(h)]=head
        layouts={r["layout"] for r in dev}
        cities={weather_city(r) for r in dev}
        test=evaluate(hold,h,head,layouts)
        test["by_load"]={load:evaluate(subset,h,head,layouts) if (subset:=[r for r in hold if r["load"]==load]) else {"n":0,"status":"not evaluated"}
                         for load in ("heat-only","cool-only","mixed")}
        test["cohorts"]={}
        for layout in ("known","unseen"):
            for city in ("known","unseen"):
                subset=[r for r in hold if (r["layout"] in layouts)==(layout=="known")
                        and (weather_city(r) in cities)==(city=="known")]
                test["cohorts"][layout+"_layout__"+city+"_city"]=evaluate(subset,h,head,layouts) if subset else {"n":0,"status":"not evaluated"}
        report["horizons"][str(h)]={"train_only_model_selection":cv,
            "prior_scale":head["prior_scale"],"guard_status":head["gate"]["status"],"heldout":test}
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    (out/"model.json").write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("archive","prospective","fresh"),required=True)
    p.add_argument("--data",type=Path); p.add_argument("--scores",type=Path); p.add_argument("--out",type=Path)
    a=p.parse_args()
    defaults={"archive":(PROJECT/"data/pairs.jsonl",PROJECT/"comparison/archive/original_scores.jsonl"),
              "prospective":(PROJECT/"data/prospective/pairs.jsonl",PROJECT/"comparison/original_scores.jsonl"),
              "fresh":(HERE/"data/pairs.jsonl",None)}
    d,s=defaults[a.panel]
    r=train_panel(a.data or d,a.scores or s,a.out or HERE/"results"/a.panel,a.panel)
    for h,v in r["horizons"].items():
        e=v["heldout"]
        print(h,"alpha",v["train_only_model_selection"].get("residual_selected"),
              "MAE",e["total_mae"],"rank wins",e["strict_sign_agreement"],
              "guarded switches",e["choices"]["residual_with_learned_guard"]["switches"],"rank gate",e["rank_transfer_pass"])
