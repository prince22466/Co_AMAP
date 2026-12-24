"""Optional predeclared long replay: first heldout state, fixed two candidate sources.

Never selects based on measured short-window outcomes. Validate the existing
first-action labels exactly, then observe through a common next-day end.
"""
import argparse
import csv
from datetime import datetime,timedelta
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
sys.path.insert(0,str(HERE.parent/"campaign2"))
sys.path.insert(0,str(HERE.parent/"campaign3"))
from collect_active import unique_menu,procedural_worker_slots
from collect_zones import rich_zone_features,save_zone_scores
import collect


class LongReplay(collect.Branches):
    def __init__(self,a,work,state,short_rows,short_evidence):
        super().__init__(a,work)
        self.state=state;self.known=short_rows;self.evidence=short_evidence
        self.indices=[]
        self.attempts=[]
        if state is not None:
            self.indices=[state["native_best_index"]]
            other=next((j for j in state["selected_indices"] if state["candidate_sources"][str(j)]=="random_family_coverage"),None)
            if other is not None:self.indices.append(other)

    def hook(self,d):
        inc=int(d["best_idx"]);a=self.args;st=self.state
        if self.child or st is None or self.tick!=st["tick"] or int(d["self"]._cur_ahu_idx)!=st["ahu"]:
            return inc
        collect.check(not self.samples,"unexpected repeated long anchor")
        menu,_=unique_menu(d)
        collect.check(inc==st["incumbent_index"] and d["labels"][inc]==st["incumbent"] and
                      menu==st["native_menu_indices"] and [float(d["costs"][j]) for j in menu]==st["native_menu_scores"],
                      "native long-replay decision/menu differs from prior capture")
        for j in self.indices:
            plan=dict(state_id=st["state_id"],candidate_id=j,tick=self.tick,ahu=st["ahu"],load=st["load"],
                      incumbent=d["labels"][inc],challenger=d["labels"][j],**rich_zone_features(d,inc,j))
            if j in self.known:
                old=self.known[j]
                collect.check(all(plan[k]==old[k] for k in ("x","features","zone_count","zone_mask","zone_features",
                                                            "score_incumbent","score_challenger")),"long-fork causal input drift")
            self.samples.append(plan)
        from numba import _helperlib as rng
        streams=(rng.rnd_get_np_state_ptr,rng.rnd_get_py_state_ptr)
        py,numpy=random.getstate(),np.random.get_state(); jit=[rng.rnd_get_state(ptr()) for ptr in streams]
        for kind,j in [("noop",inc),*((f"alt-{j}",j) for j in self.indices)]:
            pid=os.fork()
            if pid==0:
                self.child=(self.tick,kind);self.trace=[]
                random.setstate(py);np.random.set_state(numpy)
                for ptr,seedstate in zip(streams,jit):rng.rnd_set_state(ptr(),seedstate)
                return j
            collect.check(collect.wait_child(pid,a.arm_timeout)==0,f"long {kind} fork failed")
        return inc

    def build_outputs(self):
        if self.state is None:return [],[],0
        collect.check(len(self.samples)==len(self.indices),"predeclared state not reached")
        a=self.args;layout,weather=a.scenario.split("/");t=self.state["tick"]
        base=self.trace[t:];noop=json.loads(self.trace_path(t,"noop").read_text())
        collect.check(noop==base,"long no-change replay differs")
        collect.check(datetime.fromisoformat(base[-1]["end"]).replace(tzinfo=None)==a.fixed_end,
                      "fixed long simulation endpoint differs")
        rows=[];receipts=[];noops=0
        for plan in self.samples:
            j=plan["candidate_id"]
            alt=json.loads(self.trace_path(t,f"alt-{j}").read_text())
            collect.check(len(alt)==len(base) and all(b["occ_hash"]==c["occ_hash"] and b["end"]==c["end"]
                              for b,c in zip(base,alt)), "long occupancy/timestamp mismatch")
            orig_attempt=next(v for v in self.state["attempts"] if v["candidate_id"]==j)
            collect.check(orig_attempt["first_action_sha256"]==alt[0]["action"] and
                          self.state["parent_first_action_sha256"]==base[0]["action"],"long first command differs")
            if orig_attempt["status"]!="paired":
                noops+=1
                self.attempts.append(dict(candidate_id=j,original_status=orig_attempt["status"],retained=False))
                continue
            row=dict(split="holdout",case=a.case,layout=layout,weather=weather,date=a.start.split()[0],reset_at=a.start,**plan)
            item=dict(state_id=plan["state_id"],candidate_id=j,tick=t,ahu=plan["ahu"],
                      actual_intervention_end=base[0]["end"],actual_followthrough_end=base[-1]["end"],
                      matched_noop_steps=len(noop),components=list(collect.COMPONENTS),next_opening=None)
            for n in (10,48):
                row[f"adv_{n}"],item[f"outcome_{n}"]=collect.label(base,alt,n)
            oldrow=self.known[j];olde=self.evidence[j]["outcome_10"]
            collect.check(row["adv_10"]==oldrow["adv_10"] and item["outcome_10"]==olde,
                          "original 50-minute native outcomes do not reproduce")
            opening=collect.verified_opening(base)
            if opening is not None:
                norm,o=collect.label(base,alt,len(base))
                row.update(adv_opening=norm,opening_n_steps=len(base),opening_tick=opening)
                item["next_opening"]=dict(opening_tick_end=base[opening]["end"],adv_to_fixed_end=norm,**o)
            item["safety"]={k:dict(full=collect.safety_window(path),
                                   opening_first_hour=(collect.safety_window(path[opening:opening+12]) if opening is not None else None))
                            for k,path in (("incumbent",base),("challenger",alt))}
            self.attempts.append(dict(candidate_id=j,original_status="paired",retained=True,
                                      verified_next_opening=opening is not None))
            rows.append(row);receipts.append(item)
        return rows,receipts,noops


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--short-panel",type=Path,default=HERE/"data")
    p.add_argument("--case",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with (HERE/"followthrough_plan.tsv").open() as f:
        planned={r["case"] for r in csv.DictReader(f,delimiter="\t")}
    collect.check(a.case in planned,"case not predeclared for long followthrough")
    shortrec=json.loads((a.short_panel/"receipts"/f"{a.case}.json").read_text())
    st=shortrec["states"][0] if shortrec["states"] else None
    shortrows=[json.loads(i) for i in (a.short_panel/"pairs.jsonl").read_text().splitlines()]
    selected=(st["state_id"] if st is not None else None)
    known={r["candidate_id"]:r for r in shortrows if r["case"]==a.case and r["state_id"]==selected}
    evidence={r["candidate_id"]:r for r in shortrec["rows"] if r["state_id"]==selected}
    start=datetime.fromisoformat(shortrec["actual_start"])
    fixed_end=datetime.combine(start.date()+timedelta(days=1),datetime.strptime("10:05","%H:%M").time())
    end_tick=int((fixed_end-start).total_seconds()//300)-1
    a.out.mkdir(parents=True,exist_ok=False)
    if st is None:
        (a.out/"receipt.json").write_text(json.dumps(dict(case=a.case,status="no accepted short-panel state, no replacement",
                                                          predeclared=True),indent=2)+"\n")
        (a.out/"pairs.jsonl").write_text("")
        return
    params=SimpleNamespace(repo=a.repo.resolve(),case=a.case,scenario=shortrec["scenario"],split="holdout",
                           start=start.strftime("%Y-%m-%d %H:%M"),seed=shortrec["seed"],samples=2,warm=0,
                           spacing=1,probe_steps=shortrec["probe_steps"],end_tick=end_tick,fixed_end=fixed_end,safety_details=True,
                           arm_timeout=2400,generator_seed=shortrec["generator_seed"])
    sys.path.insert(0,str(params.repo))
    from Co_Kaggle.g8.rl.common import simulator as sim
    data=a.data_root.resolve();sim.default_data_root=lambda:data
    cfgdir=data/"smart_buildings/training_scenarios"/params.scenario
    collect.check(all(hashlib.sha256((cfgdir/k).read_bytes()).hexdigest()==v for k,v in shortrec["source_files_sha256"].items()),
                  "reopening replay source scenario changed")
    collect.make_policies=save_zone_scores
    with procedural_worker_slots(data,params.generator_seed),tempfile.TemporaryDirectory() as d:
        b=LongReplay(params,Path(d),st,known,evidence)
        try:
            collect.simulate(params,a.out.resolve(),Path(d),b)
        except BaseException:
            if b.child:
                traceback.print_exc()
                os._exit(2)
            raise
    p=a.out/"receipt.json";r=json.loads(p.read_text())
    r.update(predeclared=True,state_id=st["state_id"],original_short_receipt_sha256=hashlib.sha256((a.short_panel/"receipts"/f"{a.case}.json").read_bytes()).hexdigest(),
             attempts=b.attempts,fixed_end_sim_clock=fixed_end.isoformat(),scenario_source=shortrec["scenario_source"],
             generator_seed=shortrec["generator_seed"])
    collect.check(r["config_sha256"]==shortrec["config_sha256"],"reopening replay reset/seed mismatch")
    p.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
