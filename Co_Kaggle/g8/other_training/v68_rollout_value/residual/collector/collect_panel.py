"""Prospective residual critic labels: exact short forks for native feasible V68 choices."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import traceback
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0,str(PROJECT/"collector"))
sys.path.insert(0,str(PROJECT/"comparison"))
import collect
from replay_original import robust_parts, save_instrumented_scores


def family(label):
    for prefix,name in (("sat_","sat"),("pulse_cool_","pulse_cool"),("sync_heat_","sync_heat"),
                        ("free_econ_","free_econ"),("edge_","edge")):
        if label.startswith(prefix):
            return name
    return label


def regime(d):
    heat = np.max(d["demand"]) > 0.02
    cool = np.min(d["demand"]) < -0.02
    return "mixed" if heat and cool else "heat-only" if heat else "cool-only" if cool else "neutral"


def distinct(d, i, j):
    if bool(d["run0"][i]) != bool(d["run0"][j]):
        return True
    if not d["run0"][i]:
        return False
    return any(np.max(np.abs(np.asarray(d[k][i])-np.asarray(d[k][j]))) > 1e-7
               for k in ("sat0","recirc0","peak0","dampers","valve0"))


def select_alt(d, counts):
    inc = int(d["best_idx"])
    if d["forecast_risk"] or not np.isfinite(d["costs"][inc]):
        return None
    valid = [j for j in np.flatnonzero(np.isfinite(d["costs"])) if j != inc and distinct(d, inc, j)]
    if not valid:
        return None
    # Prefer least-observed challenger family within this planned case.
    # Among the equally sampled families, use smallest original cost.
    return int(min(valid,key=lambda j:(counts.get(family(d["labels"][j]),0),
                                d["costs"][j], int(j))))


def feature_record(d,inc,alt):
    actor = d["self"]
    cost = d["costs"]
    ref_valid = bool(np.isfinite(cost[0]))
    pi, pa = robust_parts(d,inc), robust_parts(d,alt)
    hour_valid = math.isfinite(actor.ctx_hod)
    hod = float(actor.ctx_hod) if hour_valid else 0.
    people_valid = math.isfinite(actor.ctx_people)
    tank_valid = math.isfinite(actor.ctx_tank) and 310<=actor.ctx_tank<=350
    x = dict(outside_K=d["outside"], return_K=d["returning"],
             upper_margin_K=d["real_high"]-np.max(d["current"]),
             lower_margin_K=np.min(d["current"])-d["real_low"],
             avg_free_drift_K=np.mean(d["idle"]-d["current"]),
             max_heat_demand=max(0.,np.max(d["demand"])),
             max_cool_demand=max(0.,-np.min(d["demand"])),
             mean_gain=np.mean(d["gain"]), mean_memory=np.mean(d["mem"]),
             mean_sigma=np.mean(d["sig"]), zone_count=len(d["current"]),
             occupied_zone_fraction=float(np.mean(~d["vacant"])),
             hour_sin=math.sin(2*math.pi*hod/24),hour_cos=math.cos(2*math.pi*hod/24),
             hour_valid=hour_valid,ctx_now=actor.ctx_now,ctx_soon=actor.ctx_soon,
             ctx_weekday=actor.ctx_weekday,ctx_people=actor.ctx_people if people_valid else 0.,
             people_valid=people_valid,ctx_tank=actor.ctx_tank if tank_valid else 0.,tank_valid=tank_valid,
             end_steps=actor.end_steps,w_elec0=d["w_elec"][0],w_gas0=d["w_gas"][0],
             reference_score=cost[0] if ref_valid else cost[inc],reference_valid=ref_valid,
             predicted_inc=cost[inc],predicted_alt=cost[alt],
             operating_inc=pi["operating"],operating_alt=pa["operating"],
             terminal_inc=pi["terminal"],terminal_alt=pa["terminal"])
    for suffix,j in (("inc",inc),("alt",alt)):
        for name,field in (("run0","run0"),("sat","sat0"),("recirc","recirc0"),
                            ("air","air0"),("peak","peak0"),("valve","valve0")):
            x[f"{name}_{suffix}"]=np.sum(d[field][j])
    x={k:float(v) for k,v in x.items()}
    collect.check(all(math.isfinite(v) for v in x.values()),"nonfinite causal feature")
    # Compatibility vector: same seven cooling features, with cooling demand clipped >=0
    # to extend the log domain to pure heating. Do not treat heating as archived cooling data.
    supplied=lambda j: min(d["sat0"][j],d["recirc0"][j]*d["returning"]+(1-d["recirc0"][j])*d["outside"])
    oldx=[(x["outside_K"]-290)/10,x["upper_margin_K"]/2,x["avg_free_drift_K"]/.1,
          math.log1p(x["max_cool_demand"])/.7,(x["sat_alt"]-x["sat_inc"])/3,
          (supplied(alt)-supplied(inc))/3, math.log(max(.1,x["air_alt"])/max(.1,x["air_inc"]))/.5]
    return dict(features=x,x=np.clip(oldx,-8,8).tolist(),score_incumbent=float(cost[inc]),
                score_challenger=float(cost[alt]),score_reference_p10=float(cost[0]) if ref_valid else None,
                incumbent_parts=pi,challenger_parts=pa,
                raw_argmin_index=int(np.argmin(cost)),incumbent_index=inc,challenger_index=alt)


class ShortChildTrace(list):
    """Stop only a fork child once its final native reward was recorded."""
    def __init__(self, branches):
        super().__init__()
        self.branches=branches
    def append(self, item):
        super().append(item)
        if len(self)==self.branches.args.horizon:
            self.branches.finish_child()


class PanelBranches(collect.Branches):
    def __init__(self,args,work):
        super().__init__(args,work)
        self.counts={}
        self.observed_regimes={}
    def hook(self,d):
        inc=int(d["best_idx"])
        a=self.args
        if self.child or self.tick<a.warm or self.tick>=a.probe_steps:
            return inc
        mode=regime(d)
        self.observed_regimes[mode]=self.observed_regimes.get(mode,0)+1
        if (self.tick-self.last<a.spacing or len(self.samples)>=a.samples or
                mode=="neutral" or (a.target_load!="any" and a.target_load!=mode)):
            return inc
        alt=select_alt(d,self.counts)
        if alt is None:
            return inc
        self.last=self.tick
        label=d["labels"][alt]
        grp=family(label)
        self.counts[grp]=self.counts.get(grp,0)+1
        self.samples.append(dict(tick=self.tick,ahu=int(d["self"]._cur_ahu_idx),load=mode,
                                 incumbent=d["labels"][inc],challenger=label,
                                 **feature_record(d,inc,alt)))
        from numba import _helperlib as rng
        streams=(rng.rnd_get_np_state_ptr,rng.rnd_get_py_state_ptr)
        py,numpy=random.getstate(),np.random.get_state()
        jit=[rng.rnd_get_state(ptr()) for ptr in streams]
        for kind,j in (("noop",inc),("alt",alt)):
            pid=os.fork()
            if pid==0:
                self.child=(self.tick,kind)
                self.trace=ShortChildTrace(self)
                random.setstate(py)
                np.random.set_state(numpy)
                for ptr,state in zip(streams,jit):
                    rng.rnd_set_state(ptr(),state)
                return j
            collect.check(collect.wait_child(pid,a.arm_timeout)==0,f"{kind} fork failed")
        return inc

    def build_outputs(self):
        a=self.args; layout,weather=a.scenario.split("/")
        rows=[]; evidence=[]; noops=0
        for sam in self.samples:
            t=sam["tick"]; base=self.trace[t:t+a.horizon]
            noop,alt=[json.loads(self.trace_path(t,k).read_text()) for k in ("noop","alt")]
            collect.check(len(noop)==len(base)==len(alt)==a.horizon and noop==base,
                          f"exact noop parity failed at {t}")
            collect.check(all(b["occ_hash"]==c["occ_hash"] and b["end"]==c["end"]
                              for b,c in zip(base,alt)), f"exogenous path mismatch at {t}")
            if base[0]["action"]==alt[0]["action"]:
                noops+=1
                continue
            row=dict(split=a.split,case=a.case,layout=layout,weather=weather,date=a.start.split()[0],
                     reset_at=a.start,**sam)
            item=dict(tick=t,ahu=sam["ahu"],actual_intervention_end=base[0]["end"],
                      actual_followthrough_end=base[-1]["end"],matched_noop_steps=len(noop),
                      components=list(collect.COMPONENTS),next_opening=None)
            for n in (10,48):
                if n<=a.horizon:
                    row[f"adv_{n}"],item[f"outcome_{n}"]=collect.label(base,alt,n)
                    row[f"cold_steps_delta_{n}"],row[f"hot_steps_delta_{n}"]=item[f"outcome_{n}"]["delta"][-2:]
            rows.append(row); evidence.append(item)
        return rows,evidence,noops


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--manifest",type=Path,default=HERE/"panel.tsv")
    p.add_argument("--case",required=True)
    p.add_argument("--horizon",type=int,choices=(10,48),default=10)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with args.manifest.open(encoding="utf-8") as f:
        matches=[r for r in csv.DictReader(f,delimiter="\t") if r["case"]==args.case]
    collect.check(len(matches)==1,"case missing or ambiguous")
    row=matches[0]
    params=SimpleNamespace(repo=args.repo.resolve(), case=row["case"], scenario=row["scenario"],
             start=row["start"],split=row["split"],seed=int(row["seed"]),samples=int(row["samples"]),
             target_load=row["target_load"],probe_steps=int(row["probe_steps"]),warm=8,spacing=10,
             horizon=args.horizon,end_tick=int(row["probe_steps"])+args.horizon-1,
             safety_details=False,arm_timeout=600)
    datetime.strptime(params.start,"%Y-%m-%d %H:%M")
    args.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(params.repo))
    collect.make_policies=save_instrumented_scores
    with tempfile.TemporaryDirectory() as d:
        b=PanelBranches(params,Path(d))
        try:
            collect.simulate(params,args.out.resolve(),Path(d),b)
        except BaseException:
            if b.child:
                traceback.print_exc()
                os._exit(2)
            raise
    file=args.out/"receipt.json"
    rec=json.loads(file.read_text())
    rec.update(horizon=args.horizon,target_load=params.target_load,
               observed_regime_decisions=b.observed_regimes,attempted_families=b.counts,
               pristine_parent_action_checks=params.end_tick,
               manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    file.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(f"Captured {rec['pairs']} distinct {args.horizon}-tick interventions, observed {b.observed_regimes}")


if __name__=="__main__":
    main()
