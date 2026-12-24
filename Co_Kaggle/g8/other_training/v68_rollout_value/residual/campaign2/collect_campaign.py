"""Common-state, multi-alternative native 50-minute counterfactual campaign."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import traceback
from types import SimpleNamespace

import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"collector"))
sys.path.insert(0,str(PROJECT/"collector"))
sys.path.insert(0,str(PROJECT/"comparison"))
import collect
from collect_panel import ShortChildTrace, distinct, family, feature_record, regime
from replay_original import save_instrumented_scores


def enumerate_alternatives(d):
    inc=int(d["best_idx"])
    if d["forecast_risk"] or not np.isfinite(d["costs"][inc]):
        return []
    valid=[j for j in np.flatnonzero(np.isfinite(d["costs"])) if j!=inc and distinct(d,inc,j)]
    return [int(j) for j in valid]


def select_alternatives(d,quota,capture_seed):
    """Uniform family-stratified sampling with a private RNG; no measured outcome."""
    rng=random.Random(capture_seed)
    eligible=enumerate_alternatives(d)
    by_family={}
    for j in eligible:
        by_family.setdefault(family(d["labels"][j]),[]).append(j)
    names=sorted(by_family)
    rng.shuffle(names)
    for name in names:
        rng.shuffle(by_family[name])
    selected=[]
    while len(selected)<quota and any(by_family.values()):
        for name in names:
            if len(selected)>=quota:
                break
            pool=by_family[name]
            while pool:
                j=pool.pop()
                if all(distinct(d,j,k) for k in selected):
                    selected.append(j)
                    break
    return selected,eligible


class Campaign(collect.Branches):
    def __init__(self,a,work):
        super().__init__(a,work)
        self.states=[]
        self.state_receipts=[]
        self.observed_regimes={}
        self.gateway_duplicates=0

    def hook(self,d):
        inc=int(d["best_idx"])
        a=self.args
        if self.child or self.tick<a.warm or self.tick>=a.probe_steps:
            return inc
        mode=regime(d)
        self.observed_regimes[mode]=self.observed_regimes.get(mode,0)+1
        if (self.tick-self.last<a.spacing or len(self.states)>=a.max_states or mode=="neutral"):
            return inc
        ahu=int(d["self"]._cur_ahu_idx)
        # A distinct deterministic sampling stream; never touches plant RNG.
        sample_seed=f"{a.case}:{a.seed}:{self.tick}:{ahu}"
        selected,eligible=select_alternatives(d,a.max_alternatives,sample_seed)
        if not selected:
            return inc
        self.last=self.tick
        state=dict(state_id=f"{a.case}:{self.tick}:{ahu}",tick=self.tick,ahu=ahu,load=mode,
                   incumbent=d["labels"][inc],incumbent_index=inc,
                   finite_distinct_candidate_indices=eligible,selected_indices=selected,
                   selected_templates=[d["labels"][j] for j in selected],
                   plans=[],capture_seed=sample_seed)
        self.states.append(state)
        for j in selected:
            row=dict(state_id=state["state_id"],tick=self.tick,ahu=ahu,load=mode,
                     incumbent=d["labels"][inc],challenger=d["labels"][j],
                     candidate_id=j,**feature_record(d,inc,j))
            state["plans"].append(row)
            self.samples.append(row) # collector receipt counts attempted alternatives
        from numba import _helperlib as rng
        streams=(rng.rnd_get_np_state_ptr,rng.rnd_get_py_state_ptr)
        py,numpy=random.getstate(),np.random.get_state()
        jit=[rng.rnd_get_state(ptr()) for ptr in streams]
        # Exactly one unchanged control per state, not per alternative.
        for kind,j in [("noop",inc),*((f"alt-{j}",j) for j in selected)]:
            pid=os.fork()
            if pid==0:
                self.child=(self.tick,kind)
                self.trace=ShortChildTrace(self)
                random.setstate(py)
                np.random.set_state(numpy)
                for ptr,seedstate in zip(streams,jit):
                    rng.rnd_set_state(ptr(),seedstate)
                return j
            collect.check(collect.wait_child(pid,a.arm_timeout)==0,f"{kind} fork failed")
        return inc

    def build_outputs(self):
        a=self.args
        layout,weather=a.scenario.split("/")
        rows=[]; evidence=[]; noops=0
        for state in self.states:
            t=state["tick"]
            base=self.trace[t:t+a.horizon]
            ctrl=json.loads(self.trace_path(t,"noop").read_text())
            collect.check(len(ctrl)==len(base)==a.horizon and ctrl==base,f"exact control parity failure: {t}")
            actual_actions={base[0]["action"]}
            attempts=[]; sr=[]; ev=[]
            for plan in state["plans"]:
                alt=json.loads(self.trace_path(t,f"alt-{plan['candidate_id']}").read_text())
                collect.check(len(alt)==len(base) and all(b["occ_hash"]==c["occ_hash"] and b["end"]==c["end"]
                              for b,c in zip(base,alt)), f"exogenous path mismatch: {t}")
                attempt=dict(candidate_id=plan["candidate_id"],challenger=plan["challenger"],
                             first_action_sha256=alt[0]["action"])
                if alt[0]["action"] in actual_actions:
                    if alt[0]["action"]==base[0]["action"]:
                        noops+=1; attempt["status"]="same_gateway_as_incumbent"
                    else:
                        self.gateway_duplicates+=1; attempt["status"]="same_gateway_as_prior_challenger"
                    attempts.append(attempt)
                    continue
                actual_actions.add(alt[0]["action"])
                row=dict(split=a.split,case=a.case,layout=layout,weather=weather,date=a.start.split()[0],
                         reset_at=a.start,**plan)
                item=dict(state_id=state["state_id"],candidate_id=row["candidate_id"],tick=t,ahu=state["ahu"],
                          actual_intervention_end=base[0]["end"],actual_followthrough_end=base[-1]["end"],
                          matched_noop_steps=len(ctrl),components=list(collect.COMPONENTS),next_opening=None)
                row["adv_10"],item["outcome_10"]=collect.label(base,alt,10)
                row["cold_steps_delta_10"],row["hot_steps_delta_10"]=item["outcome_10"]["delta"][-2:]
                sr.append(row);ev.append(item)
                attempt["status"]="paired"; attempts.append(attempt)
            for row in sr:
                row["state_alt_count"]=len(sr)
            rows.extend(sr);evidence.extend(ev)
            self.state_receipts.append(dict(
                **{k:v for k,v in state.items() if k!="plans"},matched_noop_steps=len(ctrl),
                parent_first_action_sha256=base[0]["action"],parent_observation_after_step_sha256=base[0]["obs"],
                incumbent_component_totals=collect.rowsum(base).tolist(),
                attempts=attempts,retained_alternatives=len(sr)))
        return rows,evidence,noops


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--case",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.manifest.open(encoding="utf-8") as f:
        rows=[r for r in csv.DictReader(f,delimiter="\t") if r["case"]==a.case]
    collect.check(len(rows)==1,"case missing or ambiguous")
    r=rows[0]; states=int(r["max_states"]); alts=int(r["max_alternatives"])
    params=SimpleNamespace(repo=a.repo.resolve(),case=r["case"],split=r["split"],
                scenario=r["scenario"],start=r["start"],seed=int(r["seed"]),
                max_states=states,max_alternatives=alts,samples=states*alts,
                probe_steps=int(r["probe_steps"]),warm=8,spacing=15,horizon=10,
                end_tick=int(r["probe_steps"])+9,safety_details=False,arm_timeout=600)
    datetime.strptime(params.start,"%Y-%m-%d %H:%M")
    collect.check(states>0 and alts>0,"invalid limits")
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(params.repo))
    collect.make_policies=save_instrumented_scores
    with tempfile.TemporaryDirectory() as d:
        branches=Campaign(params,Path(d))
        try:
            collect.simulate(params,a.out.resolve(),Path(d),branches)
        except BaseException:
            if branches.child:
                traceback.print_exc()
                os._exit(2)
            raise
    receipt=a.out/"receipt.json"
    rec=json.loads(receipt.read_text())
    rec.update(horizon=10,target_load="any",max_states=states,max_alternatives=alts,
               states=branches.state_receipts,gateway_duplicate_challengers=branches.gateway_duplicates,
               observed_regime_decisions=branches.observed_regimes,
               pristine_parent_action_checks=params.end_tick,
               manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest())
    receipt.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(f"{len(rec['states'])} shared states, {rec['pairs']} real alternatives; {branches.gateway_duplicates} duplicate gateway commands")

if __name__=="__main__":
    main()
