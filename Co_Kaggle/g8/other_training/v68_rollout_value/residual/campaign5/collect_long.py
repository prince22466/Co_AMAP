"""Actual long paired returns: outcome-enriched fit audit + prospective random panels."""
import argparse
import csv
from datetime import datetime,timedelta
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

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"campaign2"))
sys.path.insert(0,str(HERE.parent/"campaign3"))
sys.path.insert(0,str(HERE.parent/"campaign4"))
from collect_active import unique_menu,procedural_worker_slots
from collect_campaign import regime
from collect_zones import rich_zone_features,save_zone_scores
import collect

AUDIT="prior_short_outcome_selected"
RANDOM_DEV="prospective_random_development"
BLIND="prospective_blind_holdout"


def material(row):
    y=row["adv_10"]
    return y[0]<-1e-12 and y[1]<-1e-12 and y[2]<=1e-12 and sum(y)<=-.001


def audit_source(preset):
    if preset["label_source"]!=AUDIT:return None
    root=HERE.parent/preset["source_campaign"]/"data"
    file=root/"receipts"/f"{preset['source_case']}.json"
    rec=json.loads(file.read_text())
    rows=[json.loads(i) for i in (root/"pairs.jsonl").read_text().splitlines()]
    source=[r for r in rows if r["state_id"]==preset["source_state_id"]]
    collect.check(source and all(r["split"]=="train" and r["case"]==preset["source_case"] for r in source),
                  "audit attempted to use prior holdout or missing state")
    collect.check(rec["scenario"]==preset["scenario"] and rec["seed"]==int(preset["seed"]) and
                  datetime.fromisoformat(rec["actual_start"])==datetime.fromisoformat(preset["start"]),
                  "audit source reset/layout/seed differs")
    state=next(v for v in rec["states"] if v["state_id"]==preset["source_state_id"])
    good=[r for r in source if material(r)];bad=[r for r in source if not material(r)]
    winner=min(good,key=lambda r:(sum(r["adv_10"]),r["candidate_id"]))
    nonwinner=min(bad,key=lambda r:(abs(r["score_challenger"]-winner["score_challenger"]),r["candidate_id"]))
    collect.check(winner["candidate_id"]==int(preset["winner_candidate_id"]) and
                  nonwinner["candidate_id"]==int(preset["nonwinner_candidate_id"]),"locked winner/nonwinner selection changed")
    by={r["candidate_id"]:r for r in source}
    evidence={r["candidate_id"]:r for r in rec["rows"] if r["state_id"]==state["state_id"]}
    return dict(state=state,rows=by,evidence=evidence,indices=[winner["candidate_id"],nonwinner["candidate_id"]],
                receipt_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                data_sha256=hashlib.sha256((root/"pairs.jsonl").read_bytes()).hexdigest())


def stratified_candidates(menu,rng):
    """Uniform draw in each disjoint native cost half, outcome/model independent."""
    if len(menu)==1:return [(menu[0],"random_only_finite",1.)]
    half=(len(menu)+1)//2
    strata=((menu[:half],"random_low_native_score"),(menu[half:],"random_high_native_score"))
    return [(rng.choice(xs),name,1/len(xs)) for xs,name in strata if xs]


class LongBranches(collect.Branches):
    def __init__(self,a,work,archive):
        super().__init__(a,work)
        self.archive=archive
        self.state=None
        self.state_log=[]
        self.attempts=[]

    def hook(self,d):
        inc=int(d["best_idx"]);a=self.args
        if self.child or self.state is not None or self.tick>=a.probe_steps:return inc
        ahu=int(d["self"]._cur_ahu_idx)
        mode=regime(d)
        if self.archive:
            st=self.archive["state"]
            if self.tick!=st["tick"] or ahu!=st["ahu"]:return inc
            menu,eligible=unique_menu(d)
            collect.check(inc==st["incumbent_index"] and d["labels"][inc]==st["incumbent"] and mode==st["load"] and
                          set(eligible)==set(st["finite_distinct_candidate_indices"]), "retrospective decision/menu mismatch")
            if "native_menu_indices" in st:
                collect.check(menu==st["native_menu_indices"] and [float(d["costs"][j]) for j in menu]==st["native_menu_scores"],
                              "prior native full-menu score mismatch")
            picked=[(self.archive["indices"][0],"prior_material_winner",None),
                    (self.archive["indices"][1],"matched_short_nonwinner",None)]
            collect.check(all(j in eligible for j,_,_ in picked),"prior chosen candidate now infeasible")
            # Prior selected indices may be gateway-distinct while a numerically
            # equivalent unsampled projected proposal precedes them in the full
            # menu. Preserve actual prior command identity and include if needed.
            for j,_,_ in picked:
                if j not in menu:
                    raise ValueError("prior retained candidate missing from unique native menu")
            pinclude=None;draw=None
        else:
            if self.tick<a.warm or mode=="neutral":return inc
            menu,eligible=unique_menu(d)
            if not menu:return inc
            rng=random.Random(f"{a.case}:{a.seed}:{self.tick}:{ahu}:long-random")
            pinclude=.30;draw=rng.random()
            event=dict(tick=self.tick,ahu=ahu,eligible_unique=len(menu),state_probability=pinclude,
                       draw=draw,accepted=draw<pinclude)
            self.state_log.append(event)
            if draw>=pinclude:return inc
            picked=stratified_candidates(menu,rng)
        scores=[float(d["costs"][j]) for j in menu]
        self.state=dict(state_id=f"{a.case}:{self.tick}:{ahu}",tick=self.tick,ahu=ahu,load=mode,
                        incumbent=d["labels"][inc],incumbent_index=inc,
                        native_menu_indices=menu,native_menu_scores=scores,
                        finite_distinct_candidate_indices=eligible,
                        selected_indices=[j for j,_,_ in picked],state_probability=pinclude,draw=draw)
        for j,kind,prob in picked:
            row=dict(state_id=self.state["state_id"],candidate_id=j,tick=self.tick,ahu=ahu,load=mode,
                     incumbent=d["labels"][inc],challenger=d["labels"][j],label_source=a.label_source,
                     selection_group=kind,p_candidate_within_stratum=prob,p_state_include_conditional=pinclude,
                     native_menu_indices=menu,native_menu_scores=scores,native_rank=menu.index(j),
                     native_best_index=menu[0],source_campaign=a.source_campaign,source_case=a.source_case,
                     source_state_id=a.source_state_id,source_candidate_id=j if self.archive else None,
                     scenario_source=a.source,generator_seed=a.generator_seed,
                     **rich_zone_features(d,inc,j))
            if self.archive:
                old=self.archive["rows"][j]
                collect.check(all(row[k]==old[k] for k in ("incumbent","challenger","x","features","zone_count","zone_mask","zone_features",
                                                            "score_incumbent","score_challenger")),"prior fit causal feature mismatch")
            self.samples.append(row)
        from numba import _helperlib as rnglib
        streams=(rnglib.rnd_get_np_state_ptr,rnglib.rnd_get_py_state_ptr)
        py,numpy=random.getstate(),np.random.get_state(); jit=[rnglib.rnd_get_state(ptr()) for ptr in streams]
        for kind,j in [("noop",inc),*((f"alt-{r['candidate_id']}",r["candidate_id"]) for r in self.samples)]:
            pid=os.fork()
            if pid==0:
                self.child=(self.tick,kind);self.trace=[]
                random.setstate(py);np.random.set_state(numpy)
                for ptr,seedstate in zip(streams,jit):rnglib.rnd_set_state(ptr(),seedstate)
                return j
            collect.check(collect.wait_child(pid,a.arm_timeout)==0,f"long {kind} fork failed")
        return inc

    def build_outputs(self):
        if self.state is None:
            collect.check(self.archive is None,"expected prior fit state not reached")
            return [],[],0
        a=self.args;layout,weather=a.scenario.split("/");t=self.state["tick"]
        base=self.trace[t:];ctrl=json.loads(self.trace_path(t,"noop").read_text())
        collect.check(ctrl==base,"exact long no-change parity failed")
        collect.check(datetime.fromisoformat(base[-1]["end"]).replace(tzinfo=None)==a.fixed_end,
                      "fixed next-day endpoint differs")
        opening=collect.verified_opening(base)
        rows=[];receipts=[];noops=0;seen={base[0]["action"]}
        for plan in self.samples:
            j=plan["candidate_id"]
            alt=json.loads(self.trace_path(t,f"alt-{j}").read_text())
            collect.check(len(alt)==len(base) and all(b["occ_hash"]==c["occ_hash"] and b["end"]==c["end"]
                              for b,c in zip(base,alt)), "long occupancy/timestamp mismatch")
            attempt=dict(candidate_id=j,selection_group=plan["selection_group"],first_action_sha256=alt[0]["action"])
            if self.archive:
                old=self.archive["state"]
                oldattempt=next(v for v in old["attempts"] if v["candidate_id"]==j)
                collect.check(oldattempt["status"]=="paired" and oldattempt["first_action_sha256"]==alt[0]["action"] and
                              old["parent_first_action_sha256"]==base[0]["action"],"prior fit first command mismatch")
            if alt[0]["action"] in seen:
                collect.check(self.archive is None,"prior real paired action became duplicate")
                noops+=1; attempt["status"]="duplicate_gateway"
                self.attempts.append(attempt)
                continue
            seen.add(alt[0]["action"])
            row=dict(split=a.split,case=a.case,layout=layout,weather=weather,date=a.start.split()[0],reset_at=a.start,**plan)
            item=dict(state_id=row["state_id"],candidate_id=j,tick=t,ahu=row["ahu"],
                      actual_intervention_end=base[0]["end"],actual_followthrough_end=base[-1]["end"],
                      matched_noop_steps=len(ctrl),components=list(collect.COMPONENTS),next_opening=None)
            for n in (10,48):
                row[f"adv_{n}"],item[f"outcome_{n}"]=collect.label(base,alt,n)
                row[f"cold_steps_delta_{n}"],row[f"hot_steps_delta_{n}"]=item[f"outcome_{n}"]["delta"][-2:]
            if self.archive:
                short=self.archive["rows"][j];e=self.archive["evidence"][j]["outcome_10"]
                collect.check(row["adv_10"]==short["adv_10"] and item["outcome_10"]==e,"prior 50m native outcome mismatch")
            if opening is not None:
                norm,o=collect.label(base,alt,len(base))
                row.update(adv_opening=norm,opening_n_steps=len(base),opening_tick=opening)
                item["next_opening"]=dict(opening_tick_end=base[opening]["end"],adv_to_fixed_end=norm,**o)
            item["safety"]={k:dict(full=collect.safety_window(path),
                                   opening_first_hour=(collect.safety_window(path[opening:opening+12]) if opening is not None else None))
                            for k,path in (("incumbent",base),("challenger",alt))}
            attempt.update(status="paired",verified_opening=opening is not None);self.attempts.append(attempt)
            rows.append(row);receipts.append(item)
        for r in rows:r["state_alt_count"]=len(rows)
        self.state.update(parent_first_action_sha256=base[0]["action"],matched_noop_steps=len(ctrl),
                          incumbent_component_totals=collect.rowsum(base).tolist(),
                          retained_alternatives=len(rows),attempts=self.attempts,
                          opening_tick=opening,opening_tick_end=base[opening]["end"] if opening is not None else None)
        return rows,receipts,noops


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--case",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.manifest.open() as f:
        rows=[r for r in csv.DictReader(f,delimiter="\t") if r["case"]==a.case]
    collect.check(len(rows)==1,"case missing or ambiguous")
    r=rows[0]; old=audit_source(r);start=datetime.fromisoformat(r["start"])
    fixed=datetime.combine(start.date()+timedelta(days=1),datetime.strptime("10:05","%H:%M").time())
    end_tick=int((fixed-start).total_seconds()//300)-1
    params=SimpleNamespace(repo=a.repo.resolve(),case=r["case"],scenario=r["scenario"],split=r["split"],
             start=r["start"],seed=int(r["seed"]),samples=2,warm=8,spacing=1,probe_steps=int(r["probe_steps"]),
             end_tick=end_tick,fixed_end=fixed,safety_details=True,arm_timeout=2400,
             label_source=r["label_source"],source=r["source"],generator_seed=int(r["generator_seed"]) if r["generator_seed"] else None,
             source_campaign=r["source_campaign"] or None,source_case=r["source_case"] or None,
             source_state_id=r["source_state_id"] or None)
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(params.repo))
    from Co_Kaggle.g8.rl.common import simulator as sim
    data=a.data_root.resolve();sim.default_data_root=lambda:data
    cfgdir=data/"smart_buildings/training_scenarios"/params.scenario
    hashes={name:hashlib.sha256((cfgdir/name).read_bytes()).hexdigest() for name in ("config.gin","floor_plan.npy","zone_map.npy")}
    collect.make_policies=save_zone_scores
    with procedural_worker_slots(data,params.generator_seed),tempfile.TemporaryDirectory() as d:
        b=LongBranches(params,Path(d),old)
        try:
            collect.simulate(params,a.out.resolve(),Path(d),b)
        except BaseException:
            if b.child:
                traceback.print_exc()
                os._exit(2)
            raise
    p=a.out/"receipt.json";receipt=json.loads(p.read_text())
    receipt.update(label_source=params.label_source,source_case=params.source_case,source_campaign=params.source_campaign,
                   source_state_id=params.source_state_id,
                   source_receipt_sha256=old["receipt_sha256"] if old else None,source_data_sha256=old["data_sha256"] if old else None,
                   scenario_source=params.source,generator_seed=params.generator_seed,source_files_sha256=hashes,
                   fixed_end_sim_clock=fixed.isoformat(),state=b.state,considered_state_events=b.state_log,
                   manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),pristine_parent_action_checks=end_tick)
    p.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(f"{receipt['pairs']} real 50m/4h pairs, {sum(x['next_opening'] is not None for x in receipt['rows'])} verified opening labels")

if __name__=="__main__":
    main()
