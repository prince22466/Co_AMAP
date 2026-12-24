"""Model-directed development acquisition; independent random locked tests."""
import argparse
from contextlib import contextmanager
import fcntl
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
import time
import traceback
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"campaign2"))
sys.path.insert(0,str(HERE.parent/"campaign3"))
from collect_campaign import Campaign,enumerate_alternatives,ShortChildTrace,distinct,family,regime
from collect_zones import rich_zone_features,save_zone_scores
import collect

FROZEN_MODEL=HERE.parent/"campaign3/results/fresh/model.json"
FROZEN_SHA="4cca56f957302a7b64a53f4aab5707b177ba15881046a0dbc2f3de8b4b3e2caf"


def unique_menu(d):
    """Deduplicate proposed actions; retain the exact native lowest-cost alternative."""
    eligible=sorted(enumerate_alternatives(d),key=lambda j:(d["costs"][j],j))
    menu=[]
    for j in eligible:
        if all(distinct(d,j,k) for k in menu):
            menu.append(j)
    return menu,eligible


def stable_choice_probabilities(logits):
    """Relative softmax preference over all finite menu actions and incumbent logit 0."""
    logits=np.asarray(logits,dtype=float)
    collect.check(np.isfinite(logits).all(),"nonfinite acquisition logits")
    x=np.append(logits,0.); z=np.exp(x-x.max()); p=z/z.sum()
    return p[:-1],float(p[-1])


def choose_candidates(d,menu,max_alts,kind,rng,pmodel=None):
    """Native minimum always included; model preferences ONLY during active acquisition."""
    chosen=[menu[0]]
    source={menu[0]:"native_minimum"}
    if kind=="active_probability":
        collect.check(pmodel is not None,"active acquisition requires frozen predictions")
        model_rank=sorted(menu,key=lambda j:(-pmodel[j],j))
        for j,label in (
            (next((x for x in model_rank if x not in chosen),None),"frozen_model_top_remaining"),
            (None,"frozen_rank_disagreement"),
        ):
            if len(chosen)>=max_alts: break
            if label=="frozen_rank_disagreement":
                # Prefer a candidate ranked much higher by the learned model
                # than by native cost, if a different alternative is available.
                rank={x:i for i,x in enumerate(model_rank)}
                native={x:i for i,x in enumerate(menu)}
                left=[x for x in menu if x not in chosen]
                j=max(left,key=lambda x:(native[x]-rank[x],pmodel[x],-x)) if left else None
            if j is not None and j not in chosen:
                chosen.append(j);source[j]=label
    families={}
    for j in menu:
        if j not in chosen:
            families.setdefault(family(d["labels"][j]),[]).append(j)
    names=sorted(families);rng.shuffle(names)
    for k in names:rng.shuffle(families[k])
    while len(chosen)<max_alts and any(families.values()):
        for k in names:
            if len(chosen)>=max_alts: break
            if families[k]:
                j=families[k].pop()
                chosen.append(j);source[j]="random_family_coverage"
    return chosen,source


class ActiveCampaign(Campaign):
    def __init__(self,a,work):
        super().__init__(a,work)
        self.acquisition_log=[]
        self.coverage_states=self.active_states=0
        self.model=None
        if a.split=="train":
            # Evaluation processes never load or invoke the learned model.
            collect.check(hashlib.sha256(a.model.read_bytes()).hexdigest()==FROZEN_SHA,"frozen Campaign3 model pin mismatch")
            self.model=json.loads(a.model.read_text())
            from train_softmax import logits
            self.predict=logits

    def hook(self,d):
        inc=int(d["best_idx"]);a=self.args
        if self.child or self.tick<a.warm or self.tick>=a.probe_steps:
            return inc
        mode=regime(d)
        self.observed_regimes[mode]=self.observed_regimes.get(mode,0)+1
        if self.tick-self.last<a.spacing or len(self.states)>=a.max_states or mode=="neutral":
            return inc
        menu,eligible=unique_menu(d)
        if not menu:return inc
        ahu=int(d["self"]._cur_ahu_idx)
        seed=f"{a.case}:{a.seed}:{self.tick}:{ahu}:acquisition"
        rng=random.Random(seed)
        # Exact native menu scores are outcome-free; full distinct feasible menu
        # rather than biased sampled alternatives becomes a ranking context feature.
        scores=[float(d["costs"][j]) for j in menu]
        plans=None;pred=None;prob=None;pany=None;learned_best=None;incprob=None
        if self.model is not None:
            plans=[dict(incumbent=d["labels"][inc],challenger=d["labels"][j],
                        **rich_zone_features(d,inc,j)) for j in menu]
            _,logit=self.predict(self.model,plans)
            pr,incprob=stable_choice_probabilities(logit)
            pred={j:float(v) for j,v in zip(menu,logit)}
            prob={j:float(v) for j,v in zip(menu,pr)}
            pany=float(1-incprob)
            learned_best=max(menu,key=lambda j:(pred[j],-j))
        # Conditional probabilities at the eligible state, not marginal inverse
        # probabilities over the episode (spacing and remaining quotas matter).
        if a.split=="train":
            p_cover=.30 if self.coverage_states<a.max_states//2 else 0.
            p_active=pany if self.active_states<a.max_states-a.max_states//2 else 0.
        else:
            p_cover=.35
            p_active=0.
        uc,ua=rng.random(),rng.random()
        src="random_coverage" if uc<p_cover else "active_probability" if ua<p_active else None
        entry=dict(tick=self.tick,ahu=ahu,eligible_unique=len(menu),capture_seed=seed,
                   p_random_coverage=p_cover,p_active=p_active,p_any_alt=pany,
                   p_include_conditional=p_cover+(1-p_cover)*p_active,
                   draw_coverage=uc,draw_active=ua,accepted_acquisition_kind=src,
                   native_best_index=menu[0],frozen_best_index=learned_best,
                   disagreement=(learned_best!=menu[0]) if learned_best is not None else None)
        self.acquisition_log.append(entry)
        if src is None:return inc
        if src=="active_probability":self.active_states+=1
        else:self.coverage_states+=1
        selected,sources=choose_candidates(d,menu,a.max_alternatives,src,rng,pred)
        self.last=self.tick
        state=dict(state_id=f"{a.case}:{self.tick}:{ahu}",tick=self.tick,ahu=ahu,load=mode,
                   incumbent=d["labels"][inc],incumbent_index=inc,
                   finite_distinct_candidate_indices=eligible,selected_indices=selected,
                   selected_templates=[d["labels"][j] for j in selected],
                   plans=[],capture_seed=seed,acquisition_kind=src,
                   native_best_index=menu[0],native_menu_indices=menu,native_menu_scores=scores,
                   full_menu_frozen_logits=[pred[j] for j in menu] if pred is not None else None,
                   full_menu_frozen_choice_probs=[prob[j] for j in menu] if prob is not None else None,
                   acquisition=entry,candidate_sources={str(j):sources[j] for j in selected})
        self.states.append(state)
        for j in selected:
            row=dict(state_id=state["state_id"],tick=self.tick,ahu=ahu,load=mode,
                     incumbent=d["labels"][inc],challenger=d["labels"][j],candidate_id=j,
                     acquisition_kind=src,proposal_source=sources[j],native_rank=menu.index(j),
                     native_menu_scores=scores,native_menu_indices=menu,
                     native_best_index=menu[0],scenario_source=a.source,generator_seed=a.generator_seed,
                     frozen_model_logit=pred[j] if pred is not None else None,
                     frozen_choice_probability=prob[j] if prob is not None else None,
                     p_state_include_conditional=entry["p_include_conditional"],
                     **rich_zone_features(d,inc,j))
            state["plans"].append(row);self.samples.append(row)
        from numba import _helperlib as rnglib
        streams=(rnglib.rnd_get_np_state_ptr,rnglib.rnd_get_py_state_ptr)
        py,numpy=random.getstate(),np.random.get_state()
        jit=[rnglib.rnd_get_state(ptr()) for ptr in streams]
        for kind,j in [("noop",inc),*((f"alt-{j}",j) for j in selected)]:
            pid=os.fork()
            if pid==0:
                self.child=(self.tick,kind);self.trace=ShortChildTrace(self)
                random.setstate(py);np.random.set_state(numpy)
                for ptr,seedstate in zip(streams,jit):rnglib.rnd_set_state(ptr(),seedstate)
                return j
            collect.check(collect.wait_child(pid,a.arm_timeout)==0,f"{kind} fork failed")
        return inc



@contextmanager
def procedural_worker_slots(data,seed):
    """Bound memory for larger official procedural floors; affects no sampling."""
    if seed is None:
        yield
        return
    files=[(data/f".campaign4-procedural-slot-{i}.lock").open("a") for i in range(2)]
    held=[]
    try:
        # Seed 802 has the largest official 1418x658 grid and takes both
        # slots. Other procedural workers can use either one.
        if seed==802:
            for f in files:
                fcntl.flock(f,fcntl.LOCK_EX);held.append(f)
        else:
            while not held:
                for f in files:
                    try:
                        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);held.append(f);break
                    except BlockingIOError:
                        continue
                if not held:time.sleep(.2)
        yield
    finally:
        for f in held:fcntl.flock(f,fcntl.LOCK_UN)
        for f in files:f.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--data-root",type=Path,required=True,help="isolated official simulator Data copy from prepare_data")
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--case",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",type=Path,default=FROZEN_MODEL)
    a=p.parse_args()
    with a.manifest.open(encoding="utf-8") as f:
        rows=[r for r in csv.DictReader(f,delimiter="\t") if r["case"]==a.case]
    collect.check(len(rows)==1,"case missing or ambiguous")
    r=rows[0];states=int(r["max_states"]);alts=int(r["max_alternatives"])
    params=SimpleNamespace(repo=a.repo.resolve(),case=r["case"],split=r["split"],
                scenario=r["scenario"],start=r["start"],seed=int(r["seed"]),
                source=r["source"],generator_seed=int(r["generator_seed"]) if r["generator_seed"] else None,
                model=a.model.resolve(),max_states=states,max_alternatives=alts,samples=states*alts,
                probe_steps=int(r["probe_steps"]),warm=8,spacing=15,horizon=10,
                end_tick=int(r["probe_steps"])+9,safety_details=False,arm_timeout=600)
    datetime.strptime(params.start,"%Y-%m-%d %H:%M")
    collect.check(states>0 and alts>0,"invalid limits")
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(params.repo))
    from Co_Kaggle.g8.rl.common import simulator as sim
    data=a.data_root.resolve()
    sim.default_data_root=lambda:data # isolated local input copy; original source unchanged
    collect.make_policies=save_zone_scores
    cfgdir=data/"smart_buildings/training_scenarios"/params.scenario
    hashes={name:hashlib.sha256((cfgdir/name).read_bytes()).hexdigest()
            for name in ("config.gin","floor_plan.npy","zone_map.npy")}
    with procedural_worker_slots(data,params.generator_seed), tempfile.TemporaryDirectory() as d:
        branches=ActiveCampaign(params,Path(d))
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
               manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
               scenario_source=params.source,generator_seed=params.generator_seed,source_files_sha256=hashes,
               acquisition_model_sha256=FROZEN_SHA if r["split"]=="train" else None,
               acquisition_log=branches.acquisition_log,random_coverage_states=branches.coverage_states,
               active_probability_states=branches.active_states)
    receipt.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(f"{len(rec['states'])} shared states, {rec['pairs']} real alternatives; "
          f"{branches.active_states} active / {branches.coverage_states} random states")

if __name__=="__main__":
    main()
