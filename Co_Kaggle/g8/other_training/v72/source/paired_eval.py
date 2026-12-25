"""Lightweight stock-simulator rollouts for V68/V71/V72/V73 experiments.

Evaluation-only in accepted policy episodes: policy sees participant-facing
metadata/action spec and native gateway observations. The scorer/reward/room
truth is captured once after each official env.step, never passed to policy.
A separate parameter-search caller may consume completed trajectory summaries.
No on-policy model training or simulation is launched by importing this module.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, importlib.util, json, math, os, random, struct, sys, time
from dataclasses import dataclass
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np

FULL_STEPS=8640
OPENING_STEPS=12
V68_SHA='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
METRIC_KEYS=('energy','carbon','comfort')
PHASE_MAP={'train':'train','fit':'train','calibration':'calibration','validation':'calibration','acceptance':'acceptance','holdout':'acceptance','test':'acceptance','smoke':'smoke'}

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def ensure(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)
def phase(p):
    ensure(p in PHASE_MAP,f'unknown split/phase {p}');return PHASE_MAP[p]
def resolve(p,root):
    q=Path(p);return (q if q.is_absolute() else root/q).resolve()
def version_num(k):return int(str(k).lower().removeprefix('v'))
def fsum(values):return math.fsum(map(float,values))
def ratio(n,d):return n/d if d else None

def load_manifest(manifest:Path):
    manifest=manifest.resolve();m=read(manifest);plans=m['plans'];ensure(isinstance(plans,list) and len(plans)>0,'plans missing')
    ids=[p['id'] for p in plans];ensure(len(ids)==len(set(ids)),'duplicate scenario id')
    for p in plans:
        for k in ('config_path','config_sha256','seed','steps','building_group','climate_group','weather_group'):ensure(k in p,f'{p["id"]}: missing {k}')
        ensure(isinstance(p['seed'],int) and isinstance(p['steps'],int) and 0<p['steps']<=FULL_STEPS,'invalid process seed or horizon')
        sp=phase(p['split'])
        if sp=='acceptance':ensure(p['steps']==FULL_STEPS,'acceptance must be 8,640 exact decisions')
    # The acceptance split must never share geometry or weather-station group
    # with fitting/calibration, and no smoke case is a qualification case.
    supervised=[p for p in plans if phase(p['split']) in ('train','calibration')];held=[p for p in plans if phase(p['split'])=='acceptance'];smoke=[p for p in plans if phase(p['split'])=='smoke']
    def groups(items,key):return {p[key] for p in items}
    for k in ('building_group','weather_group','climate_group'):
        ensure(not groups(supervised,k)&groups(held,k),f'acceptance leaks {k} into fit/calibration')
    # Calibration geometry/stations must be disjoint when used for selection.
    train=[p for p in plans if phase(p['split'])=='train'];cal=[p for p in plans if phase(p['split'])=='calibration']
    for k in ('building_group','weather_group'):
        ensure(not groups(train,k)&groups(cal,k),f'calibration leaks {k} into fit')
    ensure(not groups(smoke,'building_group')&groups(held,'building_group'),'smoke geometry overlaps heldout')
    return m,manifest

def verify_assets(p,manifest,data_root):
    base=Path(manifest).parent;cfg=resolve(p['config_path'],base);ensure(cfg.is_file() and sha(cfg)==p['config_sha256'],'config bytes mismatch')
    meta=resolve(p.get('building_metadata_dir',str(cfg.parent)),base);ensure(meta.is_dir(),'missing building metadata directory')
    assets=p.get('input_sha256',{});ensure(isinstance(assets,dict),'input_sha256 must be a mapping')
    checked={}
    for name,pin in assets.items():
        src=resolve(name,base)
        if not src.is_file():src=resolve(name,data_root)
        ensure(src.is_file() and sha(src)==pin,f'input asset mismatch: {Path(name).name}');checked[str(src)]=pin
    # Static participant metadata is an input too. Do not silently substitute.
    for f in (cfg,meta/'config.yaml',meta/'floor_plan.npy',meta/'zone_map.npy'):
        if f.is_file():checked.setdefault(str(f.resolve()),sha(f))
    if phase(p['split'])=='acceptance':
        ensure(bool(assets),'acceptance must explicitly pin input assets')
        for f in (cfg,meta/'floor_plan.npy',meta/'zone_map.npy'):
            ensure(f.is_file() and str(f.resolve()) in checked,'acceptance geometry/config missing')
    return cfg,meta,checked

def state_digest(meta):
    # Receipt aid only; no environment truth or model sees this serialization.
    z={}
    for k,v in meta.items():
        if isinstance(v,np.ndarray):z[k]={'shape':list(v.shape),'dtype':str(v.dtype),'sha256':sha_bytes(np.ascontiguousarray(v).tobytes())}
        else:z[k]=str(v)
    return sha_bytes(json.dumps(z,sort_keys=True).encode())

def tail_empty():return dict(occupied_room_steps=0,occupied_person_steps=0.,cold_steps=0,hot_steps=0,over_1K=0,over_2K=0,over_5K=0,worst_cold_K=0.,worst_hot_K=0.,degree_minutes=0.,person_degree_minutes=0.)
def add_tail(s,n,c,h):
    if n<=0:return
    d=max(c,h);s['occupied_room_steps']+=1;s['occupied_person_steps']+=n;s['cold_steps']+=int(c>0);s['hot_steps']+=int(h>0);s['over_1K']+=int(d>1);s['over_2K']+=int(d>2);s['over_5K']+=int(d>5);s['worst_cold_K']=max(s['worst_cold_K'],c);s['worst_hot_K']=max(s['worst_hot_K'],h);s['degree_minutes']+=5*d;s['person_degree_minutes']+=5*n*d

def zero_terms():return dict.fromkeys(METRIC_KEYS,0.)

class TrajectoryMetrics:
    """All metrics derived from actual official RewardInfo after emitted action."""
    def __init__(self):
        self.all=tail_empty();self.opening=tail_empty();self.by_room={};self.opening_by_room={};self.episodes=[];self.occupied_prev=False;self.vacant_steps=0;self.opened_day=None;self.active=None;self.initial_occupied=None;self.zone_names=None
        self.sums=zero_terms();self.occ_hash=hashlib.sha256();self.reward_hash=hashlib.sha256();self.action_hash=hashlib.sha256()
    def update(self,step,day,stamp,act_sha,rew,terms,zones):
        self.action_hash.update(bytes.fromhex(act_sha));self.reward_hash.update(struct.pack('!dddd',float(rew),*(float(terms[k]) for k in METRIC_KEYS)))
        self.occ_hash.update(stamp.encode()+b'\0');names=sorted(zones);self.zone_names=names if self.zone_names is None else self.zone_names;ensure(self.zone_names==names,'room set changed')
        for k in METRIC_KEYS:self.sums[k]+=terms[k]
        occ=[];row=tail_empty()
        for z in names:
            n,t,lo,hi=zones[z];ensure(all(map(math.isfinite,(n,t,lo,hi))) and n>=0 and lo<=hi,'nonfinite or invalid actual room/reward labels')
            self.occ_hash.update(z.encode()+b'\0'+struct.pack('!d',n))
            if n>0:
                c=max(0.,lo-t);h=max(0.,t-hi);occ.append((z,n,c,h));add_tail(row,n,c,h);add_tail(self.all,n,c,h);add_tail(self.by_room.setdefault(z,tail_empty()),n,c,h)
        if step==0:self.initial_occupied=bool(occ)
        # An opening is first actual occupied tick of a local day after >=60
        # recorded empty minutes. Initial occupied windows without preceding
        # vacancy are left censored, not falsely labeled an opening.
        if occ and self.vacant_steps>=OPENING_STEPS and self.opened_day!=day:
            self.opened_day=day;self.active={'day':str(day),'start_step':int(step),'start_reward_end':str(stamp),'actual_steps_recorded':0,'loss_terms_sum':zero_terms(),'tail':tail_empty(),'by_room':{}};self.episodes.append(self.active)
        opening_active=self.active is not None and self.active['actual_steps_recorded']<OPENING_STEPS
        if opening_active:
            self.active['actual_steps_recorded']+=1
            for k in METRIC_KEYS:self.active['loss_terms_sum'][k]+=terms[k]
            for z,n,c,h in occ:
                add_tail(self.opening,n,c,h);add_tail(self.active['tail'],n,c,h);add_tail(self.opening_by_room.setdefault(z,tail_empty()),n,c,h);add_tail(self.active['by_room'].setdefault(z,tail_empty()),n,c,h)
            if self.active['actual_steps_recorded']==OPENING_STEPS:self.active=None
        self.vacant_steps=0 if occ else self.vacant_steps+1;self.occupied_prev=bool(occ)
        return row,opening_active
    def report(self,steps):
        return {'loss':fsum(self.sums.values())/steps,**{k:self.sums[k]/steps for k in METRIC_KEYS},'loss_components':{k:self.sums[k]/steps for k in METRIC_KEYS},'room_tail':self.all,'opening_tail':self.opening,'room_safety':{'all':self.all,'opening_hour':self.opening},'by_room':self.by_room,'opening_by_room':self.opening_by_room,'opening_windows':self.episodes,'complete_opening_windows':sum(x['actual_steps_recorded']==OPENING_STEPS for x in self.episodes),'censored_opening_windows':sum(x['actual_steps_recorded']<OPENING_STEPS for x in self.episodes),'initial_opening_left_censored':bool(self.initial_occupied),'occupancy_and_time_sha256':self.occ_hash.hexdigest(),'reward_sha256':self.reward_hash.hexdigest(),'action_sha256':self.action_hash.hexdigest()}

class OfficialEvaluator:
    """One-process runner; create fresh env and actor every trajectory.
    Public policy interface always get_action(obs); no scorer/label callbacks.
    Parameter search consumes return dictionary on allowed train/cal cases only.
    """
    def __init__(self,repo,manifest,notebooks,*,residual_api=None,freeze=None,approved_freeze_sha=None):
        self.repo=Path(repo).resolve();self.data=self.repo/'Co_Kaggle/g8/competition_material/Data';ensure(self.data.is_dir(),'simulator data missing')
        self.manifest,self.manifest_path=load_manifest(Path(manifest));self.manifest_sha=sha(self.manifest_path);self.plans={p['id']:p for p in self.manifest['plans']}
        self.notebooks={str(k).lower():Path(v).resolve() for k,v in notebooks.items()};self.notebook_pins={k:sha(v) for k,v in self.notebooks.items()};ensure(self.notebook_pins.get('v68',V68_SHA)==V68_SHA,'V68 source differs from known exact pin')
        self.residual_api_path=Path(residual_api).resolve() if residual_api else None;self.residual_api_sha=sha(self.residual_api_path) if self.residual_api_path else None;self.residual_api=None
        self.freeze=Path(freeze).resolve() if freeze else None;self.approved_freeze_sha=approved_freeze_sha;self._classes={}
        # Import lazily and once. All actual simulator interactions are through
        # unchanged public notebook get_action and official env API.
        sys.path[:0]=[str(self.repo),str(self.data)]
        from Co_Kaggle.g8.rl.common import simulator as sim
        from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
        from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
        self.sim=sim;self.energy_type=SimulatorEnergy;self.metadata=create_building_meta_data;self.load_env=load_hybrid_environment
    def _plan(self,case,steps,requested_phase):
        p=self.plans[case if isinstance(case,str) else case['id']];ensure(isinstance(case,str) or case==p,'scenario plan differs from frozen manifest')
        sp=phase(p['split']);ensure(phase(requested_phase)==sp,'case not registered for requested phase')
        n=p['steps'] if steps is None else int(steps);ensure(0<n<=p['steps'],'invalid truncated horizon')
        if sp=='acceptance':ensure(n==FULL_STEPS,'acceptance must run full exact horizon')
        return p,n,sp
    def _lock(self,variant,theta,sp):
        if sp!='acceptance':return None
        ensure(self.freeze and self.approved_freeze_sha and sha(self.freeze)==self.approved_freeze_sha,'acceptance requires explicit exact root-reviewed freeze digest')
        f=read(self.freeze);ensure(f['manifest_sha256']==self.manifest_sha and f['runner_sha256']==sha(__file__) and f['notebook_sha256']==self.notebook_pins and f['residual_api_sha256']==self.residual_api_sha,'acceptance freeze source/manifest differs')
        ensure(variant in ('v68','v71',f['candidate_variant']),'unfrozen acceptance variant')
        if variant==f['candidate_variant']:
            expected=f.get('theta_sha256')
            ensure((theta is None and expected is None) or (theta is not None and theta_digest(theta)==expected),'candidate parameter hash differs from frozen checkpoint')
        return self.approved_freeze_sha
    def _policy(self,variant,meta,spec,theta):
        path=self.notebooks[variant];ensure(sha(path)==self.notebook_pins[variant],'notebook changed')
        if variant not in self._classes:self._classes[variant]=self.sim.load_controller(version_num(variant),path=path)
        cls=self._classes[variant]
        if theta is not None:
            ensure(variant=='v73' and self.residual_api_path,'weights not supported for this notebook')
            ensure(sha(self.residual_api_path)==self.residual_api_sha,'residual source changed')
            if self.residual_api is None:
                sp=importlib.util.spec_from_file_location('v73_residual_api',self.residual_api_path);module=importlib.util.module_from_spec(sp);sys.modules[sp.name]=module;sp.loader.exec_module(module);self.residual_api=module
            self.residual_api.set_controller_weights(cls,np.asarray(theta,dtype=np.float64).copy(),enabled=True)
        return cls(meta,spec)
    def evaluate(self,theta,case,steps=None,*,variant='v73',requested_phase='train',out=None,trace=False):
        p,n,sp=self._plan(case,steps,requested_phase);variant=str(variant).lower();ensure(variant in self.notebooks,'unknown notebook variant');lock=self._lock(variant,theta,sp)
        if sp=='acceptance':ensure(out is not None,'acceptance requires distinct receipt directory')
        d=Path(out).resolve() if out else None
        if d:d.mkdir(parents=True,exist_ok=False)
        cfg,meta_dir,inputs=verify_assets(p,self.manifest_path,self.data)
        ensure(theta is None or np.isfinite(np.asarray(theta,float)).all(),'nonfinite checkpoint')
        # Reset RNG for every policy and same scenario, before env creation.
        random.seed(p['seed']);np.random.seed(p['seed'])
        started=time.monotonic();T=TrajectoryMetrics();meter=self.energy_type();trace_handle=None;wr=None;done=truncated=False;reward_seen=[];env=None
        if trace and d:
            trace_handle=gzip.open(d/'trace.csv.gz','wt',newline='');wr=csv.writer(trace_handle);wr.writerow(['step','reward_end','action_sha256','reward','energy','carbon','comfort','occupied_rooms','cold','hot','peak_cold_K','peak_hot_K','opening'])
        elif trace:ensure(False,'trace requires output directory')
        try:
            with self.sim.simulator_working_directory(self.data):
                env=self.load_env(cfg);env.metrics_path=None
                # Follow official evaluate.py private assignment, not a new
                # actual public normalizer change (local simulator uses public attr).
                env._occupancy_normalization_constant=125.0
                public_normalizer=float(env.occupancy_normalization_constant)
                configured=int(env._num_timesteps_in_episode);ensure(configured>=n,'configured simulator episode shorter than requested')
                if sp=='acceptance':ensure(configured==FULL_STEPS,'acceptance config must be exactly 8640')
                meta=self.metadata(env,meta_dir);spec=env.action_spec();policy=self._policy(variant,meta,spec,theta)
                original=env.get_reward_info_and_response
                def once(*a,**kw):
                    result=original(*a,**kw);reward_seen.append(result);return result
                env.get_reward_info_and_response=once
                obs,_=env.reset();reward_seen.clear();start=env.building.current_timestamp.isoformat()
                if p.get('start') is not None:ensure(start==p['start'],'loaded scenario start differs')
                for t in range(n):
                    arr=self.sim.validate_action(policy.get_action(obs),spec);ah=sha_bytes(arr['continuous_action'].astype('<f4',copy=False).tobytes()+arr['discrete_action'].astype('<i4',copy=False).tobytes())
                    obs,reward,done,truncated,_=env.step(arr);reward=float(reward);ensure(len(reward_seen)==1,'official reward info invoked zero/multiple times')
                    info,resp=reward_seen.pop();loss=self.sim.weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
                    ensure(math.isfinite(reward) and reward<=1e-8 and math.isclose(fsum(loss.values()),-reward,abs_tol=1e-8,rel_tol=1e-7),'official scalar reward/weighted components disagree or action rejected')
                    ensure(not (done or truncated) or t+1==n,'episode stopped before requested horizon');meter.update(info)
                    zones={z:(float(x.average_occupancy),float(x.zone_air_temperature),float(x.heating_setpoint_temperature),float(x.cooling_setpoint_temperature)) for z,x in info.zone_reward_infos.items()};stamp=info.end_timestamp.ToJsonString();day=env.building.current_timestamp.date().isoformat();row,op=T.update(t,day,stamp,ah,reward,loss,zones)
                    if wr:wr.writerow([t,stamp,ah,repr(reward),*(repr(loss[k]) for k in METRIC_KEYS),row['occupied_room_steps'],row['cold_steps'],row['hot_steps'],row['worst_cold_K'],row['worst_hot_K'],int(op)])
                    if d and (t+1)%288==0:write(d/'progress.json',{'id':p['id'],'variant':variant,'steps':t+1,'mean_loss_so_far':fsum(T.sums.values())/(t+1),'seconds':time.monotonic()-started})
                finish=env.building.current_timestamp.isoformat();metadata_sha=state_digest(meta)
                # Optional policy-visible diagnostic counters only, never private
                # physical state or score. Residual changes vs native not inferred
                # from action divergence across two different closed-loop states.
                actor=getattr(policy,'actor',None);diagnostics={}
                for name in ('_occ_veto_steps','_occ_veto_rooms','_occ_supported_steps','_occ_unsupported_steps','_v72_veto_steps','_v72_veto_rooms','_v73_changed_targets','_v73_candidate_changes','_v73_changed_actions','v73_changed_targets','v73_candidate_changes'):
                    x=getattr(actor,name,None) if actor is not None else None
                    if isinstance(x,(int,np.integer,float,np.floating)) and math.isfinite(float(x)):diagnostics[name]=float(x)
                # Do not require terminal True at exactly the official horizon:
                # stock evaluator loops exactly num_steps, older simulator versions
                # differ at last-step terminal flag. Report exact observed flags.
        finally:
            if trace_handle:trace_handle.close()
            if env is not None:env.close()
        kwh=meter.report();ensure(all(v is not None and math.isfinite(v) and v>=0 for v in kwh.values()),'actual simulator energy meter unsupported')
        ensure(sha(self.manifest_path)==self.manifest_sha and sha(self.notebooks[variant])==self.notebook_pins[variant],'manifest or notebook changed during trajectory')
        for pp,h in inputs.items():ensure(sha(pp)==h,'input bytes changed during trajectory')
        report={'scenario':p['id'],'split':sp,'building_group':p['building_group'],'climate_group':p['climate_group'],'weather_group':p['weather_group'],'seed':p['seed'],'occupancy_seed':p.get('occupancy_seed'),'convection_seed':p.get('convection_seed'),'variant':variant,'steps':n,'full_episode':n==FULL_STEPS and configured==FULL_STEPS,'configured_steps':configured,'terminated':bool(done),'truncated':bool(truncated),'source_sha256':self.notebook_pins[variant],'manifest_sha256':self.manifest_sha,'runner_sha256':sha(__file__),'freeze_sha256':lock,'checkpoint_theta_sha256':theta_digest(theta) if theta is not None else None,'config_sha256':p['config_sha256'],'input_sha256':inputs,'building_metadata_digest':metadata_sha,'start':start,'end':finish,'actual_observation_occupancy_normalizer':public_normalizer,'official_compatibility_private_occupancy_assignment':125.0,'raw_kwh':kwh,'total_raw_kwh':kwh['gas_boiler']+kwh['electric_total'],'policy_exposed_diagnostic_counters':diagnostics,'elapsed_s':time.monotonic()-started,**T.report(n)}
        if d:write(d/'receipt.json',report)
        return report

def theta_digest(theta):return sha_bytes(np.asarray(theta,dtype='<f8').reshape(-1).tobytes())
def load_theta(checkpoint):
    if checkpoint is None:return None
    if Path(checkpoint).suffix=='.npz':
        with np.load(checkpoint,allow_pickle=False) as z:a=np.array(z['theta'],dtype=np.float64)
    else:
        j=read(checkpoint);a=np.asarray(j['theta'] if isinstance(j,dict) else j,float)
    ensure(a.ndim==1 and len(a)>0 and np.isfinite(a).all(),'invalid checkpoint theta');return a

def make_freeze(manifest,notebooks,candidate_variant,out,residual_api=None,checkpoint=None,min_reduction=.10,selection_note='chosen from train/calibration only'):
    m,path=load_manifest(Path(manifest));ensure(any(phase(p['split'])=='acceptance' for p in m['plans']),'no acceptance plans');ensure(not Path(out).exists(),'freeze exists')
    pins={str(k).lower():sha(v) for k,v in notebooks.items()};ensure(pins.get('v68')==V68_SHA and 'v71' in pins and candidate_variant in pins,'both exact baselines and chosen candidate required')
    ensure(0<=min_reduction<1,'invalid minimum loss reduction');theta=load_theta(checkpoint)
    f={'manifest_sha256':sha(path),'runner_sha256':sha(__file__),'notebook_sha256':pins,'candidate_variant':candidate_variant,'residual_api_sha256':sha(residual_api) if residual_api else None,'checkpoint_sha256':sha(checkpoint) if checkpoint else None,'theta_sha256':theta_digest(theta) if theta is not None else None,'selection_note':selection_note,'acceptance_ids':[p['id'] for p in m['plans'] if phase(p['split'])=='acceptance'],'min_relative_loss_reduction_both_baselines':min_reduction,'gates':'Equal-case mean loss reduction threshold vs V68 and V71. Lower energy cost and carbon, no increased discomfort, no worse all-room/first-opening tail metrics in each paired case, raw simulator energy reported separately. Strict scope; no acceptance model tuning or retries.'}
    write(out,f);return f

def pair_check(a,b):
    for k in ('scenario','split','steps','full_episode','building_group','climate_group','weather_group','seed','occupancy_seed','convection_seed','manifest_sha256','runner_sha256','freeze_sha256','config_sha256','input_sha256','building_metadata_digest','start','end','occupancy_and_time_sha256','actual_observation_occupancy_normalizer'):
        ensure(a[k]==b[k],f'unpaired {k}: {a["scenario"]}/{a["variant"]}/{b["variant"]}')
    ensure(a['steps']>0 and a['full_episode'] and not a['truncated'] and not b['truncated'],'not full paired acceptance trajectory')
    # Exact opening intervals are driven by same observed occupancy/timestamp.
    key=lambda r:[(w['day'],w['start_step'],w['actual_steps_recorded']) for w in r['opening_windows']]
    ensure(key(a)==key(b),'occupied opening windows unpaired')

def tails_no_worse(a,b,tol=1e-8):
    # b is baseline, a candidate. Require room excursions not worsened in each
    # case, both full-window and actual opening first hour. No count scaling.
    fields=('cold_steps','hot_steps','over_1K','over_2K','over_5K','worst_cold_K','worst_hot_K','degree_minutes','person_degree_minutes');fail=[]
    def cmp(label,aa,bb):
        for k in fields:
            av=float(aa[k]);bv=float(bb[k]);
            if av>bv+tol:fail.append({'scope':label,'metric':k,'candidate':av,'baseline':bv})
    for s in ('room_tail','opening_tail'):cmp(s,a[s],b[s])
    for s in ('by_room','opening_by_room'):
        ensure(set(a[s])==set(b[s]),f'occupied room identity mismatch {s}')
        for room,stats in a[s].items():cmp(f'{s}:{room}',stats,b[s][room])
    for w0,w1 in zip(a['opening_windows'],b['opening_windows']):
        cmp('opening:'+w0['day'],w0['tail'],w1['tail'])
    return fail

def compare_acceptance(receipts,freeze,out=None):
    f=read(freeze);need=set(f['acceptance_ids']);candidate=f['candidate_variant'];rr={}
    for r in receipts:
        ensure(r['scenario'] in need and r['variant'] in ('v68','v71',candidate),'unexpected acceptance receipt')
        ensure(r['freeze_sha256']==sha(freeze) and r['source_sha256']==f['notebook_sha256'][r['variant']],'unfrozen receipt')
        k=(r['scenario'],r['variant']);ensure(k not in rr,'duplicate trajectory');rr[k]=r
    ensure(set(rr)=={(s,v) for s in need for v in ('v68','v71',candidate)},'incomplete paired acceptance panel')
    ans={};target=f['min_relative_loss_reduction_both_baselines'];tol=1e-8
    for base in ('v68','v71'):
        cases=[];fail=[];groups={}
        for s in sorted(need):
            a,b=rr[s,candidate],rr[s,base];pair_check(a,b);delta={k:a[k]-b[k] for k in ('loss','energy','carbon','comfort','total_raw_kwh')};tail_fail=tails_no_worse(a,b);case_ok=delta['comfort']<=tol and not tail_fail
            if not case_ok:fail.append(s)
            cases.append({'scenario':s,'building_group':a['building_group'],'climate_group':a['climate_group'],'baseline':{k:b[k] for k in delta},'candidate':{k:a[k] for k in delta},'delta':delta,'tail_failures':tail_fail,'case_comfort_tail_pass':case_ok,'action_hash_exact':a['action_sha256']==b['action_sha256']})
        means={k:{'candidate':float(np.mean([x['candidate'][k] for x in cases])),'baseline':float(np.mean([x['baseline'][k] for x in cases]))} for k in ('loss','energy','carbon','comfort','total_raw_kwh')}
        gain=1.-means['loss']['candidate']/means['loss']['baseline'] if means['loss']['baseline']>0 else None
        for field in ('building_group','climate_group'):
            groups[field]={}
            for g in sorted({x[field] for x in cases}):
                z=[x for x in cases if x[field]==g];groups[field][g]={'n':len(z),'delta_mean':{k:float(np.mean([x['delta'][k] for x in z])) for k in means},'all_case_comfort_tail_pass':all(x['case_comfort_tail_pass'] for x in z)}
        gate=bool(gain is not None and gain>=target-tol and means['energy']['candidate']<means['energy']['baseline'] and means['carbon']['candidate']<means['carbon']['baseline'] and means['comfort']['candidate']<=means['comfort']['baseline']+tol and not fail)
        ans[base]={'equal_case_means':means,'relative_loss_reduction':gain,'required_reduction':target,'passed_strict_gate':gate,'failed_case_tails_or_discomfort':fail,'groups':groups,'paired_cases':cases}
    final={'candidate_variant':candidate,'scenario_count':len(need),'freeze_sha256':sha(freeze),'both_baseline_gates_pass':all(x['passed_strict_gate'] for x in ans.values()),'comparisons':ans,'scope':'Full paired local official simulator acceptance only, not public leaderboard qualification.'}
    if out:write(out,final)
    return final

def cli():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run');r.add_argument('--repo',type=Path,required=True);r.add_argument('--manifest',type=Path,required=True);r.add_argument('--case',required=True);r.add_argument('--phase',required=True,choices=('train','calibration','acceptance','smoke'));r.add_argument('--variant',required=True);r.add_argument('--notebook',action='append',required=True,help='v68=/path or v71=/path etc; acceptance requires all pinned notebook paths');r.add_argument('--steps',type=int);r.add_argument('--checkpoint',type=Path);r.add_argument('--residual-api',type=Path);r.add_argument('--freeze',type=Path);r.add_argument('--approved-freeze-sha');r.add_argument('--out',type=Path,required=True);r.add_argument('--trace',action='store_true')
    f=sub.add_parser('freeze');f.add_argument('--manifest',type=Path,required=True);f.add_argument('--notebook',action='append',required=True);f.add_argument('--candidate-variant',required=True);f.add_argument('--checkpoint',type=Path);f.add_argument('--residual-api',type=Path);f.add_argument('--min-reduction',type=float,default=.10);f.add_argument('--selection-note',required=True);f.add_argument('--out',type=Path,required=True)
    c=sub.add_parser('compare');c.add_argument('--freeze',type=Path,required=True);c.add_argument('--receipt',type=Path,action='append',required=True);c.add_argument('--out',type=Path,required=True)
    a=p.parse_args();notebooks=dict(z.split('=',1) for z in a.notebook) if a.command!='compare' else None
    if a.command=='run':
        e=OfficialEvaluator(a.repo,a.manifest,notebooks,residual_api=a.residual_api,freeze=a.freeze,approved_freeze_sha=a.approved_freeze_sha);result=e.evaluate(load_theta(a.checkpoint),a.case,a.steps,variant=a.variant,requested_phase=a.phase,out=a.out,trace=a.trace);print(json.dumps({k:result[k] for k in ('scenario','variant','steps','loss','energy','carbon','comfort','full_episode')}))
    elif a.command=='freeze':make_freeze(a.manifest,notebooks,a.candidate_variant,a.out,a.residual_api,a.checkpoint,a.min_reduction,a.selection_note);print('freeze SHA',sha(a.out))
    else:compare_acceptance([read(x) for x in a.receipt],a.freeze,a.out);print('paired acceptance report',a.out.name)
if __name__=='__main__':cli()
