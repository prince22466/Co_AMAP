"""Common-seed native V68 feedback-policy window experiments (research only)."""
import argparse, csv
from datetime import datetime,timedelta
import hashlib,json,math,os,random,sys,tempfile,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
C6=HERE.parent/"campaign6"
sys.path.insert(0,str(C6))
from collect_dense import DenseBranches,make_loader,source_record as c6_source,worker_slot,write_jsonl,sha
from schema import GLOBAL_NAMES,FOCAL_ZONE_NAMES,CANDIDATE_NAMES
import collect
from score_policy import choose,project_menu,get_native,DIRS,RADII

WINDOW_STEPS=24
EPS=1e-12
C6_MODEL_SHA="1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1"
AXES_SHA="1391ba7130d37e74ca8bad645ec8ded5dad44fdff482d8afe55eeb80e26bdc12"

def read_manifest(path):
    with path.open() as f:rows=list(csv.DictReader(f,delimiter="\t"))
    collect.check(len(rows)==10 and len({r["case"] for r in rows})==10,"duplicate/incomplete C7 manifest")
    collect.check({p:sum(r["phase"]==p for r in rows) for p in ("gradient","line","blind")}=={"gradient":4,"line":2,"blind":4},"phase size changed")
    for r in rows:
        collect.check(int(r["window_steps"])==WINDOW_STEPS and r["split"]==("holdout" if r["phase"]=="blind" else "train"),"manifest phase/split/window mismatch")
        interval(r)
    return rows

def interval(r):
    start=datetime.fromisoformat(r["start"]);win=datetime.fromisoformat(r["window_start"])
    fixed=datetime.combine(start.date()+timedelta(days=1),datetime.strptime("10:05","%H:%M").time())
    seconds=(win-start).total_seconds()
    t=int(seconds//300);end=int((fixed-start).total_seconds()//300)-1
    collect.check(win.date()==start.date() and seconds%300==0 and t>=8 and t+48<=end,"invalid fixed intervention window")
    return t,end,fixed

def source_record(r,root,repo):
    if r["dataset"]!="campaign5":return c6_source(r,root,repo)
    # New generator-only geometry screened in C5 but not simulated in C5/C6.
    collect.check(r["generator_seed"]=="903" and r["phase"]=="blind","unexpected blind procedural source")
    d=root/"smart_buildings/training_scenarios"/r["scenario"]
    hashes={n:sha(d/n) for n in ("config.gin","config.yaml","floor_plan.npy","zone_map.npy")}
    old=json.loads((C6.parent/"campaign5/generation/generated_screen.json").read_text())
    collect.check(old["selected_seed"]!=903 and hashes==old["candidates"]["903"]["files_sha256"],"blind generator source mismatch")
    return hashes

def read_plan(path,phase,axes_path,manifest):
    policy=json.loads(path.read_text())
    collect.check(policy["phase"]==phase and not policy.get("stop",True) and policy["axes_sha256"]==sha(axes_path),"policy set phase/pin/stop mismatch")
    radius=float(policy["menu_radius"])
    collect.check(radius in RADII,"unsupported frozen menu radius")
    expected=[r["case"] for r in read_manifest(manifest) if r["phase"]==phase]
    collect.check(list(policy["cases"])==expected,"policy not assigned to predeclared case order")
    for case,arms in policy["cases"].items():
        ids=[p["proposal_id"] for p in arms]
        collect.check(len(set(ids))==len(ids) and "zero" in ids,"missing/duplicate macro arm")
        by={p["proposal_id"]:np.asarray(p["theta"],dtype=float) for p in arms}
        collect.check(np.array_equal(by["zero"],np.zeros(2)),"nonzero native control")
        for p in arms:
            b=by[p["proposal_id"]]
            collect.check(b.shape==(2,) and np.isfinite(b).all() and np.linalg.norm(b)<=1.+1e-12 and p["menu_radius"]==radius,
                          "invalid bounded arm coefficients")
        if phase=="gradient":
            collect.check(set(ids)=={"zero","d0_minus","d0_plus","d1_minus","d1_plus"},"both gradient directions must be tested on every case")
            for i,d in enumerate(DIRS):
                collect.check(np.allclose(by[f"d{i}_minus"],-d,rtol=0,atol=1e-15) and np.allclose(by[f"d{i}_plus"],d,rtol=0,atol=1e-15),"gradient direction changed")
        elif phase=="line":
            collect.check(set(ids)=={"zero","half","one"} and np.allclose(by["half"],.5*by["one"],rtol=0,atol=1e-15),"line scale changed")
        elif phase=="blind":
            collect.check(len(ids)==2 and any(np.any(b) for b in by.values()),"blind requires exactly zero and one frozen nonzero policy")
    if phase!="gradient":
        first=next(iter(policy["cases"].values()))
        collect.check(all(v==first for v in policy["cases"].values()),"learned policy must be identical across cases")
    return policy

def macro_label(base,alt,n):
    collect.check(0<n<=min(len(base),len(alt)),"truncated macro horizon")
    b=collect.rowsum(base[:n]);a=collect.rowsum(alt[:n]);d=a-b;den=float(sum(b[:3]))
    return dict(n=n,incumbent=b.tolist(),challenger=a.tolist(),delta=d.tolist(),relative_to_incumbent_total=den,
                normalized_ECD=(d[:3]/den).tolist() if den>EPS else None,
                normalized_total=float(sum(d[:3])/den) if den>EPS else None)

def action_sequence_digest(trace):
    return hashlib.sha256("\n".join(r["action"] for r in trace).encode()).hexdigest()

def command_alias(d,j):
    if not bool(d["run0"][j]):return "planned_off"
    # Exact native *proposed* local command alias, never claimed actual
    # gateway change until replay has finished (shared water and projections).
    vals={k:np.asarray(d[k][j]) for k in ("sat0","recirc0","peak0","dampers","valve0")}
    return collect.digest(vals)

class WindowPolicy:
    """Fork before baseline/ANY AHU dispatch, not at a selected mid-AHU hook."""
    def __init__(self,native,branches):
        self.native=native
        self.actor=native.actor
        self.branches=branches
    def get_action(self,obs):
        self.branches.before_action()
        return self.native.get_action(obs)

class WindowBranches(DenseBranches):
    def __init__(self,a,work,out,axes,proposals,census):
        super().__init__(a,work,out)
        self.axes=axes;self.proposals=proposals;self.census=census
        self.arm=None;self.started=False;self.menus=[];self.logs=[];self.pending={}
        self.skips={"warning":0,"nonfinite_reference":0,"native_parity_mismatch":0}
    def active(self):
        return self.args.window_start_tick<=self.tick<self.args.window_start_tick+WINDOW_STEPS

    def before_action(self):
        # The parent and branches use the same start, even if an entire
        # window contains no native eligible decision.
        if self.args.phase=="census" or self.child or self.started or self.tick!=self.args.window_start_tick:
            return
        self.started=True
        t=self.tick
        from numba import _helperlib as rlib
        streams=(rlib.rnd_get_np_state_ptr,rlib.rnd_get_py_state_ptr)
        py, numpy=random.getstate(),np.random.get_state()
        jit=[rlib.rnd_get_state(ptr()) for ptr in streams]
        for p in self.proposals:
            pid=os.fork()
            if pid==0:
                self.child=(t,p["proposal_id"]);self.arm=p
                self.trace=[];self.contexts={};self.exogenous={};self.final_hashes={}
                self.logs=[];self.menus=[];self.pending={};self.projection_checks=0
                self.skips={k:0 for k in self.skips}
                random.setstate(py);np.random.set_state(numpy)
                for ptr,seedstate in zip(streams,jit):rlib.rnd_set_state(ptr(),seedstate)
                return
            collect.check(collect.wait_child(pid,self.args.arm_timeout)==0,f"C7 policy arm {p['proposal_id']} failed")

    def observe_context(self,d):
        super().observe_context(d)
        # Census sim is intentionally truncated but inference features must
        # describe the same full known calendar cutoff as subsequent arms.
        self.contexts[self.tick]["global_features"][GLOBAL_NAMES.index("remaining_steps_to_fixed_cutoff")]=self.args.full_end_tick-self.tick
        # Only current/next-tick features are needed online, raw measured
        # sensor sequences remain in trace audits. Previous command retained.
        for k in list(self.contexts):
            if k<self.tick-1:del self.contexts[k]

    def feature_row(self,d,j,inc,role):
        row=super().feature_row(d,j,inc,role)
        row["remaining_steps"]=self.args.full_end_tick-self.tick
        return row

    def hook(self,d):
        inc=int(d["best_idx"]);a=self.args
        if not self.active():return inc
        if d["forecast_risk"]:
            self.skips["warning"]+=1;return inc
        c=np.asarray(d["costs"],dtype=float)
        if not len(c) or not np.isfinite(c[0]) or not np.isfinite(c[inc]):
            self.skips["nonfinite_reference"]+=1;return inc
        ids=[int(j) for j in np.flatnonzero(np.isfinite(c))]
        frac=float(d["self"].min_gain_frac)
        if get_native(ids,c[ids],frac)!=inc:
            self.skips["native_parity_mismatch"]+=1;return inc
        rows=[self.feature_row(d,j,inc,"native" if j==inc else "candidate") for j in ids]
        ahu=int(d["self"]._cur_ahu_idx)
        if not self.child:
            if a.phase in ("census","gradient"):
                self.menus.append(dict(split="train",case=a.case,tick=self.tick,ahu=ahu,candidate_indices=ids,
                    costs=c[ids].tolist(),phi=project_menu(rows,self.axes),native_index=inc,min_gain_frac=frac,
                    command_aliases=[command_alias(d,j) for j in ids]))
            selected=inc;log=dict(native=inc,choice=inc,reason="native_parent")
        elif not any(self.arm["theta"]):
            # Native equation was independently checked above.
            selected=inc;log=dict(native=inc,choice=inc,reason="exact_zero")
        else:
            selected,log=choose(rows,self.arm["theta"],self.axes,{"menu_radius":self.arm["menu_radius"]},frac)
            collect.check(int(selected) in ids,"learned selector attempted nonfinite native candidate")
        self.pending.setdefault(self.tick,[]).append(rows[ids.index(int(selected))])
        self.logs.append(dict(tick=self.tick,ahu=ahu,selected=int(selected),native=inc,changed=int(selected)!=inc,
                              selected_planned_alias=command_alias(d,int(selected)),native_planned_alias=command_alias(d,inc),
                              **{k:v for k,v in log.items() if k not in ("native","choice")}))
        return int(selected)

    def observe_command(self,d):
        # Same exact command projection contract as C6; check each own-state
        # selected candidate, including noops and repeated native decisions.
        t=self.tick
        self.final_hashes[t]=collect.digest({"continuous_action":d["continuous"],"discrete_action":d["discrete"]})
        for row in self.pending.pop(t,[]):
            lo,hi=row["room_slice"];unit=d["baseline"].ahus[row["ahu"]]
            z=np.asarray(row["focal_zone_features"]);cand=np.asarray(row["candidate_features"])
            val=lambda k:cand[CANDIDATE_NAMES.index(k)]
            run=int(val("run"));collect.check(int(d["discrete"][unit["run"]])==run,"chosen run command mismatch")
            for field,key in (("air","candidate_air"),("valves","candidate_valve")):
                collect.check(np.allclose(d[field][lo:hi],z[:,FOCAL_ZONE_NAMES.index(key)],rtol=1e-10,atol=1e-10),
                              "chosen local valve/air request mismatch")
            if run:
                for field,v in (("pressure",np.clip(.2*val("peak")**2-1,-1,1)),("supply",np.clip((val("sat_K")-295)/10,-1,1)),
                                ("recirc",np.clip(2*val("recirc")-1,-1,1))):
                    collect.check(math.isclose(float(d["continuous"][unit[field]]),float(v),abs_tol=1e-7),"chosen native continuous command mismatch")
                expected=np.clip(2*z[:,FOCAL_ZONE_NAMES.index("candidate_damper")]-1,-1,1)
                actual=[d["continuous"][zone["damper"]] for zone in unit["zones"]]
                collect.check(np.allclose(actual,expected,rtol=1e-7,atol=1e-7),"chosen damper request mismatch")
            self.projection_checks+=1
        self.prev_cmd=dict(tick=t,air=np.array(d["air"],copy=True),intercept=np.array(d["intercept"],copy=True),
                           valves=np.array(d["valves"],copy=True),water_run=int(d["discrete"][d["baseline"].water_run]))

    def finish_child(self):
        if not self.child:return
        t,kind=self.child
        collect.check(not self.pending and len(self.trace)==self.args.full_end_tick-t and self.projection_checks==len(self.logs),"unverified macro branch projection or truncated trace")
        for key,digest in self.final_hashes.items():
            collect.check(digest==self.trace[key-t]["action"],"actual macro gateway hash mismatch")
        self.trace_path(t,kind).write_text(json.dumps(dict(trace=self.trace,exogenous=self.exogenous,
            hook_log=self.logs,skips=self.skips,projection_checks=self.projection_checks),allow_nan=False))
        os._exit(0)

    def build_outputs(self):
        a=self.args
        collect.check(not self.pending and len(self.trace)==a.end_tick and self.projection_checks==len(self.logs),
                      "native parent macro command parity mismatch")
        for t,h in self.final_hashes.items():collect.check(h==self.trace[t]["action"],"native parent gateway hash mismatch")
        write_jsonl(self.out/"native_trace.jsonl",self.trace)
        (self.out/"native_exogenous.json").write_text(json.dumps(self.exogenous,allow_nan=False,separators=(",",":")))
        write_jsonl(self.out/"menu_census.jsonl",self.menus)
        write_jsonl(self.out/"native_hook_log.jsonl",self.logs)
        if a.phase=="census":
            # Never fork or emit altered action in the outcome-free menu acquisition.
            collect.check(not self.started and not self.proposals and all(not r["changed"] for r in self.logs),"census changed action")
            self.zero_ticks=0
            return [],[],0
        collect.check(self.started and self.proposals and datetime.fromisoformat(self.trace[-1]["end"]).replace(tzinfo=None)==a.fixed_end,
                      "missing fixed macro window or cutoff")
        if a.phase=="gradient":
            # The exact native prefix and causally derived menu census are
            # independent of the later chosen symmetric scale.
            prefix=[json.loads(line) for line in (self.census/"native_trace.jsonl").read_text().splitlines()]
            old_menu=[json.loads(line) for line in (self.census/"menu_census.jsonl").read_text().splitlines()]
            collect.check(len(prefix)==a.window_start_tick+WINDOW_STEPS and self.trace[:len(prefix)]==prefix
                          and self.menus==old_menu,"gradient native prefix/menu changed from unlabeled census")
        t=a.window_start_tick;base=self.trace[t:];opening=collect.verified_opening(base)
        native_exog={str(k):v for k,v in self.exogenous.items() if k>=t}
        rows=[];raw={};self.zero_ticks=0
        for p in self.proposals:
            name=p["proposal_id"];arm=json.loads(self.trace_path(t,name).read_text());alt=arm["trace"]
            collect.check(len(base)==len(alt) and all(x["end"]==y["end"] and x["occ_hash"]==y["occ_hash"] for x,y in zip(base,alt)),
                          "macro time/occupancy path mismatch")
            common=set(arm["exogenous"])&set(native_exog)
            collect.check(all(arm["exogenous"][k]==native_exog[k] for k in common),"macro matched weather/occupancy sensor mismatch")
            collect.check(all(t<=r["tick"]<t+WINDOW_STEPS for r in arm["hook_log"]),"correction used outside intervention")
            changes=[r for r in arm["hook_log"] if r["changed"]]
            diff=[x["action"]!=y["action"] for x,y in zip(base,alt)]
            if not any(p["theta"]):
                collect.check(alt==base and arm["exogenous"]==native_exog and not changes,"zero macro full parity failed")
                self.zero_ticks=len(base)
            row=dict(proposal_id=name,theta=p["theta"],menu_radius=p["menu_radius"],
                hook_switches=len(changes),active_ticks_with_switch=len({r["tick"] for r in changes}),
                emitted_diff_window=int(sum(diff[:WINDOW_STEPS])),emitted_diff_after_window=int(sum(diff[WINDOW_STEPS:])),
                eligible_hooks=len(arm["hook_log"]),projection_checks=arm["projection_checks"],
                window_actions_sha256=action_sequence_digest(alt[:WINDOW_STEPS]),
                native_window_actions_sha256=action_sequence_digest(base[:WINDOW_STEPS]),
                same_exogenous_ticks=len(common),missing_exogenous_ticks=len(set(arm["exogenous"])^set(native_exog)),
                outcome_window=macro_label(base,alt,WINDOW_STEPS),
                outcome_48=macro_label(base,alt,48),outcome_end=macro_label(base,alt,len(base)),
                safety={k:dict(full=collect.safety_window(path),opening_first_hour=collect.safety_window(path[opening:opening+12]) if opening is not None else None)
                        for k,path in (("incumbent",base),("challenger",alt))},
                opening_tick=opening,opening_tick_end=base[opening]["end"] if opening is not None else None,
                next_opening=base[opening]["end"] if opening is not None else None,
                normal_legal_gateway_checks=True,skips=arm["skips"])
            rows.append(row);raw[name]=arm
        collect.check(self.zero_ticks==len(base),"missing full zero/no-action parity")
        (self.out/"macro_trace.json").write_text(json.dumps(raw,allow_nan=False,separators=(",",":")))
        return rows,rows,0

def loader(branches):
    base=make_loader(branches)
    def make(nb,work,load_controller):
        native,pristine=base(nb,work,load_controller)
        return (lambda meta,actions:WindowPolicy(native(meta,actions),branches)),pristine
    return make

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--phase",choices=("census","gradient","line","blind"),required=True)
    p.add_argument("--case",required=True);p.add_argument("--axes",type=Path,required=True)
    p.add_argument("--policy",type=Path);p.add_argument("--census-root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    matches=[r for r in read_manifest(a.manifest) if r["case"]==a.case]
    collect.check(len(matches)==1,"case missing")
    r=matches[0]
    collect.check(r["phase"]==("gradient" if a.phase=="census" else a.phase),"attempted out-of-scope phase/case")
    collect.check(sha(a.axes)==AXES_SHA,"frozen C7 projection hash changed")
    axes=json.loads(a.axes.read_text())
    collect.check(axes["factual_sha256"]=="05a4b56197080d0ae72596381c24af5f4674756a781dca7e7d552b3b43800e37"
                  and axes["factual_rows"]==8655,"projection not C6 native development freeze")
    collect.check(sha(C6/"results/model.json")==C6_MODEL_SHA,"C6 frozen model changed")
    t,full,fixed=interval(r)
    if a.phase=="census":
        collect.check(a.policy is None and a.census_root is None,"native census must use no policy or outcome selection")
        policy=None;proposals=[];census=None;end=t+WINDOW_STEPS
    else:
        collect.check(a.policy is not None,"missing frozen policy set")
        policy=read_plan(a.policy,a.phase,a.axes,a.manifest);proposals=policy["cases"][a.case]
        end=full;census=None
        if a.phase=="gradient":
            collect.check(a.census_root is not None,"gradient requires verified unlabeled census")
            census=a.census_root/r["case"]
            old=json.loads((census/"receipt.json").read_text())
            collect.check(old["phase"]=="census" and old["axes_sha256"]==sha(a.axes)
                          and old["manifest_sha256"]==sha(a.manifest)
                          and old["native_trace_sha256"]==sha(census/"native_trace.jsonl")
                          and old["menu_census_sha256"]==sha(census/"menu_census.jsonl"),"census source pin mismatch")
    params=SimpleNamespace(repo=a.repo.resolve(),case=r["case"],scenario=r["scenario"],split=r["split"],
        start=r["start"],seed=int(r["seed"]),samples=len(proposals),warm=0,spacing=1,probe_steps=t+WINDOW_STEPS,
        end_tick=end,full_end_tick=full,fixed_end=fixed,window_start_tick=t,window_steps=WINDOW_STEPS,
        phase=a.phase,safety_details=True,arm_timeout=2400,generator_seed=int(r["generator_seed"]) if r["generator_seed"] else None)
    root=a.data_root.resolve();source=source_record(r,root,params.repo)
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(params.repo))
    from Co_Kaggle.g8.rl.common import simulator as sim
    sim.default_data_root=lambda:root
    with worker_slot(params.generator_seed),tempfile.TemporaryDirectory() as tmp:
        b=WindowBranches(params,Path(tmp),a.out.resolve(),axes,proposals,census)
        collect.make_policies=loader(b)
        try:
            collect.simulate(params,a.out.resolve(),Path(tmp),b)
        except BaseException:
            if b.child:traceback.print_exc();os._exit(2)
            raise
    p=a.out/"receipt.json";receipt=json.loads(p.read_text())
    receipt.update(phase=a.phase,case=a.case,split=r["split"],cohort=r["cohort"],window_start_tick=t,window_steps=WINDOW_STEPS,
        window_start_clock=r["window_start"],full_end_tick=full,fixed_end_sim_clock=fixed.isoformat(),
        axes_sha256=sha(a.axes),c6_model_sha256=C6_MODEL_SHA,policy_set_sha256=sha(a.policy) if a.policy else None,
        pristine_parent_ticks=end,zero_nochange_ticks=b.zero_ticks,source_files_sha256=source,
        generator_seed=params.generator_seed,manifest_sha256=sha(a.manifest),native_trace_sha256=sha(a.out/"native_trace.jsonl"),
        menu_census_sha256=sha(a.out/"menu_census.jsonl"),native_exogenous_sha256=sha(a.out/"native_exogenous.json"),
        native_hook_log_sha256=sha(a.out/"native_hook_log.jsonl"),native_projection_checks=b.projection_checks,
        macro_trace_sha256=sha(a.out/"macro_trace.json") if a.phase!="census" else None,
        native_skips=b.skips,census_receipt_sha256=sha(census/"receipt.json") if census else None)
    # The reused simulator writes a provisional receipt: commit complete
    # receipt atomically only after all additional macro evidence exists.
    tmp=p.with_suffix(".complete.tmp");tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n");os.replace(tmp,p)
    print(f"{a.phase} {a.case}: {len(b.menus)} native menu records; {len(receipt['rows'])} complete policy arms; zero exact {b.zero_ticks} ticks")

if __name__=="__main__":main()
