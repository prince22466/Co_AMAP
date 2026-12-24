"""Fresh C8 randomized common-state 50-minute first-action native forks."""
import argparse,hashlib,json,math,os,random,sys,tempfile,traceback
from datetime import datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent
C6=HERE.parent/"campaign6"
sys.path.insert(0,str(C6))
from collect_dense import DenseBranches,make_loader,write_jsonl,sha
from schema import GLOBAL_NAMES
from dense_value import encode
from feature_archive import feature_names
from collect_active import unique_menu
from collect_panel import regime
from provenance import (HORIZON,SMOKE_CASE,read_manifest,stratum_limits,verify_lock)
import collect

EPS=1e-12

def readrows(path):
    return [json.loads(v) for v in path.read_text().splitlines() if v]

def metadata(d,t,case):
    inc=int(d["best_idx"])
    if d["forecast_risk"] or not np.isfinite(d["costs"][inc]):return None
    menu,eligible=unique_menu(d)
    if not menu:return None
    ahu=int(d["self"]._cur_ahu_idx)
    return dict(state_id=f"{case}:{t}:{ahu}",tick=t,ahu=ahu,load=regime(d),
                incumbent_index=inc,incumbent=d["labels"][inc],native_score=float(d["costs"][inc]),
                raw_argmin_index=int(np.argmin(d["costs"])),native_menu_indices=menu,
                native_menu_scores=[float(d["costs"][j]) for j in menu],
                native_menu_templates=[d["labels"][j] for j in menu],
                finite_distinct_candidate_indices=eligible)

def sample_plan(meta,r):
    """No reward input. Uniform eligible tick, then menu/AHU within tick."""
    allow={"state_id","tick","ahu","load","incumbent_index","incumbent","native_score","raw_argmin_index",
           "native_menu_indices","native_menu_scores","native_menu_templates","finite_distinct_candidate_indices"}
    collect.check(all(set(v)==allow for v in meta),"pre-outcome sampler allowlist: no reward or alternative outcomes")
    collect.check(len({v["state_id"] for v in meta})==len(meta),"duplicate eligible native menu")
    result=[]
    for s,(lo,hi) in enumerate(stratum_limits(r)):
        groups={}
        for v in meta:
            if lo<=v["tick"]<hi:groups.setdefault(v["tick"],[]).append(v)
        entry=dict(stratum=s,start_tick=lo,end_tick_exclusive=hi,
                   eligible_tick_count=len(groups),eligible_menu_count=sum(map(len,groups.values())))
        rng=random.Random(f"C8|{r['case']}|{r['seed']}|{s}")
        if not groups:
            result.append(dict(entry,status="empty_stratum",state=None,selection=[]));continue
        tick=rng.choice(sorted(groups))
        options=sorted(groups[tick],key=lambda v:v["ahu"])
        state=rng.choice(options)
        menu=state["native_menu_indices"]
        rest=menu[1:];selection=[dict(candidate_id=menu[0],source="native_best_mandatory",p_candidate=1.)]
        if len(rest)==1:
            selection.append(dict(candidate_id=rest[0],source="only_remaining",p_candidate=1.))
        elif rest:
            half=(len(rest)+1)//2
            for name,ids in (("random_low_half",rest[:half]),("random_high_half",rest[half:])):
                if ids:selection.append(dict(candidate_id=rng.choice(ids),source=name,p_candidate=1./len(ids)))
        collect.check(len(selection)<=3 and len({v["candidate_id"] for v in selection})==len(selection),"candidate sampling changed")
        result.append(dict(entry,status="selected",eligible_ahu_count_at_tick=len(options),p_tick=1./len(groups),
            p_ahu_given_tick=1./len(options),p_state=1./(len(groups)*len(options)),state=state,selection=selection))
    return dict(case=r["case"],source="uniform eligible tick then uniform AHU; mandatory native best plus random rank strata",
                strata=result)

class FinalSafetyRow(dict):
    """Inherited collector adds extreme_K *after* append; terminate after it."""
    def __init__(self,row,finish):
        super().__init__(row);self.finish=finish
    def __setitem__(self,key,value):
        super().__setitem__(key,value)
        if key=="extreme_K":self.finish()

class ShortSafetyTrace(list):
    def __init__(self,owner,horizon=HORIZON):
        super().__init__();self.owner=owner;self.horizon=horizon
    def append(self,row):
        collect.check(len(self)<self.horizon,"short child exceeded 10 ticks")
        if len(self)+1==self.horizon:row=FinalSafetyRow(row,self.owner.finish_child)
        super().append(row)

def short_labels(trace):
    collect.check(len(trace)==HORIZON,"short only label length mismatch")
    immediate=collect.rowsum(trace[:1])[:3];tail=collect.rowsum(trace[1:])[:3];total=collect.rowsum(trace)[:3]
    collect.check(np.allclose(immediate+tail,total,atol=1e-12,rtol=1e-12),"short measured sum mismatch")
    return dict(immediate=immediate.tolist(),tail_10=tail.tolist(),total_10=total.tolist(),horizon_steps_10=HORIZON,
                tail_48=None,total_48=None,horizon_steps_48=None,tail_end=None,total_end=None,horizon_steps_end=None)

def short_outcome(base,alt):
    collect.check(len(base)==len(alt)==HORIZON,"short pair truncated")
    b=collect.rowsum(base);a=collect.rowsum(alt);d=a-b;den=float(sum(b[:3]))
    return (d[:3]/den).tolist() if den>EPS else None,dict(
        n=HORIZON,incumbent=b.tolist(),challenger=a.tolist(),delta=d.tolist(),relative_to_incumbent_total=den)

class Census(DenseBranches):
    def __init__(self,a,work,out):
        super().__init__(a,work,out);self.menu_records=[]
    def observe_context(self,d):
        super().observe_context(d)
        # Preserve causal C6 known next-calendar cutoff, not short run length.
        self.contexts[self.tick]["global_features"][GLOBAL_NAMES.index("remaining_steps_to_fixed_cutoff")]=self.args.full_end_tick-self.tick
        # The immediate forecast feature only needs current context.
        for k in list(self.contexts):
            if k<self.tick-1:del self.contexts[k]
    def feature_row(self,d,j,inc,role):
        row=super().feature_row(d,j,inc,role)
        row["remaining_steps"]=self.args.full_end_tick-self.tick
        return row
    def hook(self,d):
        inc=int(d["best_idx"])
        if self.args.warm<=self.tick<self.args.probe_steps:
            m=metadata(d,self.tick,self.args.case)
            if m:self.menu_records.append(m)
        return inc
    def build_outputs(self):
        collect.check(len(self.trace)==self.args.probe_steps and not self.native and self.projection_checks==0,
                      "native census must be passive")
        for t,h in self.final_hashes.items():collect.check(h==self.trace[t]["action"],"census native gateway digest mismatch")
        write_jsonl(self.out/"native_trace.jsonl",self.trace)
        (self.out/"native_exogenous.json").write_text(json.dumps(self.exogenous,allow_nan=False,separators=(",",":")))
        write_jsonl(self.out/"menu_census.jsonl",self.menu_records)
        plan=sample_plan(self.menu_records,self.args.preset)
        (self.out/"sample_plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False)+"\n")
        return [],[],0

class Replay(Census):
    def __init__(self,a,work,out,census):
        super().__init__(a,work,out);self.census=census
        self.plan=json.loads((census/"sample_plan.json").read_text())
        old=readrows(census/"menu_census.jsonl")
        collect.check(self.plan==sample_plan(old,a.preset),"pre-outcome plan differs from frozen census")
        self.target={(v["state"]["tick"],v["state"]["ahu"]):v for v in self.plan["strata"] if v["state"] is not None}
        self.reached={};self.plans={};self.state_receipts=[]
    def hook(self,d):
        inc=int(d["best_idx"])
        if self.child or not self.args.warm<=self.tick<self.args.probe_steps:
            return inc
        m=metadata(d,self.tick,self.args.case)
        if m is None:return inc
        self.menu_records.append(m)
        key=(m["tick"],m["ahu"])
        if key not in self.target:return inc
        selected=self.target[key]
        collect.check(selected["state"]==m and key not in self.reached,"locked sampled state/menu mismatch")
        native=self.feature_row(d,inc,inc,"native")
        self.native[key]=native;self.reached[key]=selected;self.plans[key]={}
        for v in selected["selection"]:
            j=v["candidate_id"]
            row=self.feature_row(d,j,inc,"alternative")
            self.plans[key][j]=row;self.samples.append(row)
        from numba import _helperlib as rlib
        streams=(rlib.rnd_get_np_state_ptr,rlib.rnd_get_py_state_ptr)
        py,numpy=random.getstate(),np.random.get_state()
        jit=[rlib.rnd_get_state(ptr()) for ptr in streams]
        t=self.tick
        for kind,j in [("noop",inc),*((f"alt-{v['candidate_id']}",v["candidate_id"]) for v in selected["selection"])]:
            pid=os.fork()
            if pid==0:
                self.child=(t,kind);self.child_expected=native if j==inc else self.plans[key][j]
                self.trace=ShortSafetyTrace(self)
                self.contexts={t:self.contexts[t]};self.exogenous={t:self.exogenous[t]}
                self.final_hashes={};self.projection_checks=0
                random.setstate(py);np.random.set_state(numpy)
                for ptr,seedstate in zip(streams,jit):rlib.rnd_set_state(ptr(),seedstate)
                return j
            collect.check(collect.wait_child(pid,self.args.arm_timeout)==0,f"C8 {kind} fork failed")
        return inc

    def finish_child(self):
        if not self.child:return
        t,kind=self.child
        collect.check(len(self.trace)==HORIZON and all("extreme_K" in row for row in self.trace),"missing final short occupied-room audit")
        for k,h in self.final_hashes.items():
            collect.check(h==self.trace[k-t]["action"],"fork gateway digest mismatch")
        collect.check(self.projection_checks==1,"first candidate actual command projection not verified")
        self.trace_path(t,kind).write_text(json.dumps(dict(trace=self.trace,exogenous=self.exogenous,
            projection_checks=self.projection_checks),allow_nan=False))
        os._exit(0)

    def build_outputs(self):
        a=self.args
        collect.check(len(self.trace)==a.end_tick and set(self.target)==set(self.reached)
                      and self.projection_checks==len(self.native),"incomplete selected common-state replay")
        for t,h in self.final_hashes.items():collect.check(h==self.trace[t]["action"],"replay parent gateway digest mismatch")
        oldtrace=readrows(self.census/"native_trace.jsonl")
        oldmenus=readrows(self.census/"menu_census.jsonl")
        collect.check(self.trace[:len(oldtrace)]==oldtrace and self.menu_records==oldmenus,"exact native census prefix/menu replay mismatch")
        rows=[];receipts=[];noops=0;raw={}
        for key,selected in sorted(self.reached.items()):
            t,ahu=key
            base=self.trace[t:t+HORIZON]
            no=json.loads(self.trace_path(t,"noop").read_text())
            exog={str(k):v for k,v in self.exogenous.items() if t<=k<t+HORIZON}
            collect.check(len(base)==HORIZON and no["trace"]==base and no["exogenous"]==exog,"short exact no-change parity failed")
            sid=selected["state"]["state_id"];raw[sid]={"noop":no}
            native=dict(self.native[key],**short_labels(base),emitted_action_sha256=base[0]["action"],
                        observation_after_sha256=base[0]["obs"])
            seen={base[0]["action"]};attempts=[]
            for v in selected["selection"]:
                j=v["candidate_id"];row=self.plans[key][j]
                trial=json.loads(self.trace_path(t,f"alt-{j}").read_text())
                raw[sid][f"alt-{j}"]=trial;alt=trial["trace"]
                collect.check(len(alt)==HORIZON and all(x["end"]==y["end"] and x["occ_hash"]==y["occ_hash"] for x,y in zip(base,alt)),
                    "short matched occupancy/timestamp failed")
                common=set(trial["exogenous"])&set(exog)
                collect.check(all(trial["exogenous"][k]==exog[k] for k in common),"matched weather/schedule sensor mismatch")
                attempt=dict(candidate_id=j,source=v["source"],p_candidate=v["p_candidate"],
                            first_action_sha256=alt[0]["action"],compared_exogenous_ticks=len(common),
                            missing_exogenous_ticks=len(set(trial["exogenous"])^set(exog)))
                if alt[0]["action"] in seen:
                    attempt["status"]="same_gateway_as_incumbent" if alt[0]["action"]==base[0]["action"] else "duplicate_gateway"
                    noops+=1;attempts.append(attempt);continue
                seen.add(alt[0]["action"]);attempt["status"]="paired";attempts.append(attempt)
                challenger=dict(row,**short_labels(alt),emitted_action_sha256=alt[0]["action"],observation_after_sha256=alt[0]["obs"])
                x0=encode(native);x1=encode(challenger)
                collect.check(x0.dtype==x1.dtype==np.float64 and x0.shape==x1.shape==(243,),"C6 feature contract changed")
                adv,outcome=short_outcome(base,alt)
                ev=dict(state_id=sid,candidate_id=j,tick=t,ahu=ahu,matched_noop_steps=HORIZON,
                        components=list(collect.COMPONENTS),outcome_10=outcome,next_opening=None,
                        safety={k:dict(full=collect.safety_window(path),opening_first_hour=None)
                                for k,path in (("incumbent",base),("challenger",alt))})
                pair=dict(split=a.split,case=a.case,layout=native["layout"],weather=native["weather"],state_id=sid,
                    candidate_index=j,stratum=selected["stratum"],p_state=selected["p_state"],p_candidate=v["p_candidate"],
                    selection_source=v["source"],native_best_index=selected["state"]["native_menu_indices"][0],
                    incumbent=native,challenger=challenger,incumbent_X=x0.tolist(),challenger_X=x1.tolist(),
                    adv_10=adv,outcome_receipt=ev)
                rows.append(pair);receipts.append(ev)
            self.state_receipts.append(dict(**selected,matched_noop_steps=HORIZON,parent_first_action_sha256=base[0]["action"],
                attempts=attempts,retained_alternatives=sum(v["status"]=="paired" for v in attempts)))
        write_jsonl(self.out/"native_trace.jsonl",self.trace)
        (self.out/"native_exogenous.json").write_text(json.dumps(self.exogenous,allow_nan=False,separators=(",",":")))
        write_jsonl(self.out/"menu_replay.jsonl",self.menu_records)
        (self.out/"paired_trace.json").write_text(json.dumps(raw,allow_nan=False,separators=(",",":")))
        return rows,receipts,noops

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--phase",choices=("census","replay"),required=True);p.add_argument("--case",required=True)
    p.add_argument("--census",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    matches=[r for r in read_manifest(a.manifest) if r["case"]==a.case]
    collect.check(len(matches)==1,"unknown C8 case")
    r=matches[0]
    start=datetime.fromisoformat(r["start"])
    fixed=datetime.combine(start.date()+timedelta(days=1),datetime.strptime("10:05","%H:%M").time())
    full_end=int((fixed-start).total_seconds()//300)-1
    probe=int(r["probe_steps"])
    end=probe if a.phase=="census" else probe+HORIZON-1
    collect.check(end<=full_end,"short endpoint exceeds known calendar cutoff")
    root=a.data_root.resolve();source=verify_lock(a.manifest,r,root,a.repo.resolve())
    if a.phase=="census":
        collect.check(a.census is None,"census cannot use prior outcome")
    else:
        collect.check(a.census is not None,"replay requires frozen native census")
        old=json.loads((a.census/"receipt.json").read_text())
        collect.check(old["phase"]=="census" and old["case"]==r["case"] and old["manifest_sha256"]==sha(a.manifest)
                      and old["source_hashes_sha256"]==sha(HERE/"source_hashes.json")
                      and old["native_trace_sha256"]==sha(a.census/"native_trace.jsonl")
                      and old["menu_census_sha256"]==sha(a.census/"menu_census.jsonl")
                      and old["sample_plan_sha256"]==sha(a.census/"sample_plan.json"),"frozen census pin mismatch")
    params=SimpleNamespace(repo=a.repo.resolve(),case=r["case"],scenario=r["scenario"],split=r["split"],preset=r,
        start=r["start"],seed=int(r["seed"]),samples=12,warm=int(r["warm"]),spacing=1,probe_steps=probe,
        end_tick=end,full_end_tick=full_end,fixed_end=fixed,safety_details=True,arm_timeout=1200,pair_panel=False)
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(params.repo))
    from Co_Kaggle.g8.rl.common import simulator as sim
    sim.default_data_root=lambda:root
    with tempfile.TemporaryDirectory() as tmp:
        b=Census(params,Path(tmp),a.out.resolve()) if a.phase=="census" else Replay(params,Path(tmp),a.out.resolve(),a.census.resolve())
        collect.make_policies=make_loader(b)
        try:
            collect.simulate(params,a.out.resolve(),Path(tmp),b)
        except BaseException:
            if b.child:traceback.print_exc();os._exit(2)
            raise
    p=a.out/"receipt.json";rec=json.loads(p.read_text())
    rec.update(phase=a.phase,case=r["case"],split=r["split"],cohort=r["cohort"],dataset=r["dataset"],generator_seed=r["generator_seed"] or None,
               manifest_sha256=sha(a.manifest),source_hashes_sha256=sha(HERE/"source_hashes.json"),source_files=source,
               full_end_tick=full_end,fixed_end_sim_clock=fixed.isoformat(),pristine_parent_action_checks=end,
               native_trace_sha256=sha(a.out/"native_trace.jsonl"),native_exogenous_sha256=sha(a.out/"native_exogenous.json"),
               feature_names=feature_names(),projection_checks=b.projection_checks)
    if a.phase=="census":
        plan=json.loads((a.out/"sample_plan.json").read_text())
        rec.update(menu_census_sha256=sha(a.out/"menu_census.jsonl"),sample_plan_sha256=sha(a.out/"sample_plan.json"),
                   eligible_menus=len(b.menu_records),eligible_ticks=len({v["tick"] for v in b.menu_records}),
                   strata=plan["strata"])
    else:
        rec.update(census_receipt_sha256=sha(a.census/"receipt.json"),sample_plan_sha256=sha(a.census/"sample_plan.json"),
                   menu_replay_sha256=sha(a.out/"menu_replay.jsonl"),paired_trace_sha256=sha(a.out/"paired_trace.json"),
                   pairs_sha256=sha(a.out/"pairs.jsonl"),strata=b.plan["strata"],states=b.state_receipts,
                   exact_census_prefix_ticks=probe)
    tmp=p.with_suffix(".complete.tmp");tmp.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n");os.replace(tmp,p)
    print(f"{r['case']} {a.phase}: {len(b.menu_records)} eligible menus; {rec['pairs']} real alternatives")
if __name__=="__main__":main()
