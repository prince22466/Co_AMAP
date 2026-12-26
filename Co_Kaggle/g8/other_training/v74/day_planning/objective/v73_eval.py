"""Actual official-simulator V73 evaluation/parameter-search API.

V73 is independent of V72, built on exact e119 V71. All learned weights are
bound BEFORE fresh controller construction. True per-room occupancy/reward
labels are passively recorded AFTER the final emitted action; they never enter
policy inputs. Role-view/step locks distinguish FIT, CAL, smoke and sealed
full acceptance. Importing this module starts no simulator/evaluation.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, importlib, importlib.util, json, math, os, random, struct, sys, time
from pathlib import Path
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[_v]='1'
import numpy as np
import pandas as pd
import v73_model as model
import v73_metrics as M

FULL_STEPS=8640
SMOKE_STEPS=144
V71_SHA='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
ROLE_SCHEMA='scenario-fold-view/v1'
PARENT_MANIFEST_SHA='6804e240414a9e309b232b3e8f76a68ff9e18dda20d4feb446d98cfb4fd766b8'
PARENT_MANIFEST_LOCK='f004e5ce44d8dc39546b939d057bbe2fa27882adca249c24a3eef107e8977283'
ROLE_PINS={
 'train':('4595d313fef7169f1e74c05e0a7d4e3591c7431d1c47c9807c513fdbf08d76be','21d7bb69159034fb53162ab7cff9e2715b63b25906cf8f737f9689f4622fc948',{'tr01','tr02','tr04','tr05','tr07','tr08','tr-transfer01','tr-transfer02'}),
 'calibration':('0c890cb81e62fabe39abc4518cfec2dfc8a12c5a7a7544d7d6ad509ab9180615','8785d145a5f5356723e32ac410f5285af5ee6ccb811f0d6cb9f6c334ceb2f72e',{'v73-cal01','v73-cal02','v73-cal03'}),
 'smoke':('167c13a6e08151a0bd08a8e0bed84fc45a3acaff7d4a69158cd327e00267e646','1775e1ee4924ba780bcd2a1246b94bec68b5ac8085c3022cbee0ce7999ae256c',{'v73-smoke'}),
 'acceptance':('37fcec353392db029172d400fb38812ca15d692769687219d63772300b8d1a6d','c7fdad0beabcee33ff8d6cb7a7448f860330a9f2b9cf389037292bc15ce6dff0',{'v73-va01','v73-va02','v73-va03'}),
}
VARIANTS=('v71','v73','v73_disabled')


def stamp(s):
    p=pd.Timestamp(s);return p.tz_convert('UTC') if p.tzinfo is not None else p.tz_localize('UTC')

def source_hashes():
    return {k:M.sha(Path(__file__).with_name(k)) for k in ('v73_eval.py','v73_model.py','v73_metrics.py')}

def role_view(path,expected_sha,phase,parent_manifest_sha=None):
    """Only a single explicit role file; never glob or open another split."""
    M.ensure(phase in ROLE_PINS,'invalid role phase')
    pin,lock,registered_ids=ROLE_PINS[phase]
    M.ensure(expected_sha==pin and (parent_manifest_sha is None or parent_manifest_sha==PARENT_MANIFEST_SHA),'not the newly registered independent V73 split')
    M.ensure(M.sha(path)==pin,'unapproved role-view bytes')
    v=M.read(path);M.ensure(v['schema']==ROLE_SCHEMA and v['split']==phase and v['parent_manifest_sha256']==PARENT_MANIFEST_SHA and v['parent_manifest_lock']==PARENT_MANIFEST_LOCK and v['view_lock_sha256']==lock,'wrong role view/lock')
    plans=v['plans'];M.ensure(isinstance(plans,list) and plans,'empty role view')
    ids=[p['id'] for p in plans];M.ensure(len(set(ids))==len(ids) and set(ids)==registered_ids,'unregistered or duplicate role case')
    for p in plans:
        M.ensure(p['split']==phase and int(p['steps'])==p['steps'] and 0<p['steps']<=FULL_STEPS,'mixed role or bad horizon')
        M.ensure(all(k in p for k in ('config_path','config_sha256','data_root','building_metadata_dir','generator_module_dir','input_hashes','building_group','weather_group','climate_group','seed','occupancy_seed','convection_seed','num_rooms','num_ahus','start')),'incomplete generated scenario plan')
        if phase=='acceptance':M.ensure(p['steps']==FULL_STEPS,'acceptance must be exact 8640')
        if phase=='smoke':M.ensure(p['steps']>=SMOKE_STEPS,'smoke scenario too short')
    M.ensure(len({p['building_group'] for p in plans})==len(plans),'duplicate geometry role')
    return v,{p['id']:p for p in plans}

def create_run_lock(role_path,role_sha,phase,v71,v73,out,*,parent_manifest_sha=None,case_ids=None,max_steps=None,checkpoint=None,known_fit_smoke=False,min_relative_loss_reduction=.10,explicit_metadata_authorization=False):
    """Metadata-only freeze for exact requested role. No simulator or labels.
    Caller must independently review/approve role and resulting SHA before run.
    Acceptance requires one immutable final checkpoint and exact 8640 horizon.
    """
    M.ensure(explicit_metadata_authorization,'role metadata preparation requires approval')
    M.ensure(M.sha(v71)==V71_SHA,'wrong exact e119 V71 parent')
    view,plans=role_view(role_path,role_sha,phase,parent_manifest_sha)
    ids=sorted(plans if case_ids is None else case_ids);M.ensure(ids and len(set(ids))==len(ids) and all(k in plans for k in ids),'role case not registered')
    steps=int(max_steps) if max_steps is not None else max(plans[k]['steps'] for k in ids)
    M.ensure(0<steps<=FULL_STEPS,'invalid maximum requested steps')
    if phase=='smoke' or known_fit_smoke:M.ensure(steps==SMOKE_STEPS and len(ids)==1 and (not known_fit_smoke or phase=='train'),'integration smoke lock must be exactly one case, 144 decisions')
    if phase=='acceptance':M.ensure(checkpoint is not None and steps==FULL_STEPS and set(ids)==set(plans),'full frozen independent acceptance only')
    theta=model.load_checkpoint(checkpoint,parent_sha256=V71_SHA) if checkpoint else None
    z={'format':'v73-closed-loop-run-lock-v1','phase':phase,'purpose':'known_fit_integration_smoke' if known_fit_smoke else ('isolated_integration_smoke' if phase=='smoke' else phase),'min_relative_loss_reduction':float(min_relative_loss_reduction),'view_sha256':role_sha,'view_lock_sha256':view['view_lock_sha256'],'parent_manifest_sha256':view['parent_manifest_sha256'],'parent_manifest_lock':view['parent_manifest_lock'],'permitted_case_ids':ids,'max_steps':steps,'notebook_sha256':{'v71':M.sha(v71),'v73':M.sha(v73)},'source_sha256':source_hashes(),'checkpoint_sha256':M.sha(checkpoint) if checkpoint else None,'theta_sha256':model.theta_digest(theta) if theta is not None else None,'scope':'metadata lock only; no launch approval implied. Scores are actual simulator outcomes. Only train weights may vary within an explicitly approved FIT lock; every other candidate phase must pin checkpoint before use. 144-step smoke or truncated train prefixes never qualify full acceptance.'}
    M.ensure(0<=min_relative_loss_reduction<1,'invalid predeclared reduction');
    if phase in ('calibration','smoke','acceptance') or known_fit_smoke:M.ensure(theta is not None,'non-FIT/smoke candidate lock must pin exact checkpoint')
    M.write(out,z);return z


def capture_reward(original,buffer):
    """Bind callable separately so scalar reward cannot shadow it."""
    def capture(*a,**kw):q=original(*a,**kw);buffer.append(q);return q
    return capture

class PassiveOccupancy:
    """Capture existing aggregate getter labels and restore all hooks on exit.

    This is not an extra room occupancy sample. The organizer's num_occupants
    getter already invokes each room's occupancy API to produce a public count.
    Store values/timestamps in evaluator only; policy still receives the same
    public observation and original unmodified return value.
    """
    def __init__(self,env,names):
        self.env=env;self.names=list(names);self.building=env.building;self.occ=self.building.occupancy;M.ensure(self.building.simulator._occupancy is self.occ,'unexpected occupancy source')
        self.owner=next(k for k in type(self.building).mro() if isinstance(k.__dict__.get('num_occupants'),property));self.getter=self.owner.__dict__['num_occupants'];self.raw=self.occ.average_zone_occupancy;self.saved={};self.cap=None
    def __enter__(self):
        obj=self
        def spy(z,t1,t2):
            v=obj.raw(z,t1,t2)
            if obj.cap is not None:
                M.ensure(z not in obj.cap,'duplicate room call after native getter');obj.cap[z]=(float(v),stamp(t1),stamp(t2))
            return v
        def get(building):
            M.ensure(obj.cap is None,'nested aggregate occupancy getter');obj.cap={}
            try:pub=obj.getter.fget(building);snap=obj.cap
            finally:obj.cap=None
            now=stamp(building.current_timestamp);M.ensure(set(snap)==set(obj.names) and all(t1==now-pd.Timedelta(minutes=5) and t2==now for _,t1,t2 in snap.values()),'native occupancy label interval mismatch');obj.saved=dict(count=float(pub),labels={k:v[0] for k,v in snap.items()},clock=now);return pub
        self.occ.average_zone_occupancy=spy;self.owner.num_occupants=property(get,self.getter.fset,self.getter.fdel,self.getter.__doc__);return self
    def __exit__(self,*_):
        self.owner.num_occupants=self.getter;self.occ.average_zone_occupancy=self.raw;self.cap=None


def int_labels(y):
    a=np.asarray(y,float);return np.isfinite(a).all() and (a>=0).all() and (a==np.rint(a)).all()

def actual_room_names(policy,p):
    b=policy.baseline;rev={i:k for k,i in b.fields.items()};names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1) for u in b.ahus for z in u['zones']]
    M.ensure(len(names)==p['num_rooms'] and len(b.ahus)==p['num_ahus'] and len(names)==len(set(names)),'public room/AHU mapping differs');return b,names

def safe_json(x):
    """Preserve diagnostic numbers/booleans; nonfinite unavailable -> null."""
    if x is None or isinstance(x,(str,bool,int)):return x
    if isinstance(x,np.generic):return safe_json(x.item())
    if isinstance(x,float):return x if math.isfinite(x) else None
    if isinstance(x,np.ndarray):return safe_json(x.tolist())
    if isinstance(x,dict):return {str(k):safe_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [safe_json(z) for z in x]
    if isinstance(x,set):return sorted(safe_json(z) for z in x)
    # Do not publish arbitrary object repr/internals. A diagnostic may expose
    # unsupported types: label them explicitly instead of inventing a value.
    return {'unavailable_type':type(x).__name__}

def storage_snapshot(policy,b,obs,issued_action):
    s=policy.storage_safety;p=getattr(s,'previous',None);raw=b._value(obs,b.fields.get('hws_supply_water_temperature_sensor'));physical=float(raw) if raw is not None and np.isfinite(raw) else None
    if p is None:return {'physical_tank_K':physical,'recorded':False,'modified':False,'actual_reference_gap_K':None,'native_target_K':None,'final_issued_K':None}
    recorded_actual=float(p['actual']);issued=float(p['issued']);M.ensure(physical is not None and abs(recorded_actual-physical)<1e-4,'storage recorded measured tank mismatch')
    # Exact e119 legal normalized encoding (not a learned action adjustment).
    decoded=310.+40.*(.5+.5*float(issued_action['continuous_action'][b.water_supply]));M.ensure(abs(issued-decoded)<1e-4,'storage final command differs from emitted gateway action')
    return {'physical_tank_K':physical,'recorded':True,'modified':bool(p['modified']),'actual_reference_gap_K':float(p['gap']),'reference_K':float(p['reference']),'native_target_K':float(p['native']),'final_issued_K':issued}

def actor_stats(policy):
    """Only explicitly exposed V73 diagnostics, never evaluator truth."""
    total={}
    for name,obj in (('policy',policy),('selected_actor',policy.actor)):
        for k in ('v73_statistics','v73_diagnostics','_v73_stats','v73_stats','_v73_diagnostics','_v73_changed_targets','_v73_candidate_changes','_v73_proposals_selected'):
            if hasattr(obj,k):total[name+'.'+k]=safe_json(getattr(obj,k))
    return total

def actual_command_hash(action):return M.sha_bytes(action['continuous_action'].astype('<f4',copy=False).tobytes()+action['discrete_action'].astype('<i4',copy=False).tobytes())

class V73Evaluator:
    """One-process, sequential real episodes; worker-safe only via processes.

    User API: evaluate(theta,case,steps=None,variant='v73',requested_phase='train',
    out=None,trace=False). Return actual scalar/term/tail and action sequences.
    Never mutate weights midtrajectory. Every call fresh env/controller and same
    registered scenario seed. Exact reviewed lock required for all calls.
    """
    def __init__(self,repo,view_path,v71,v73,*,lock_path,approved_lock_sha,root_approved=False):
        self.repo=Path(repo).resolve();self.data=self.repo/'Co_Kaggle/g8/competition_material/Data';M.ensure(self.data.is_dir(),'organizer data unavailable')
        self.lock_path=Path(lock_path).resolve();M.ensure(root_approved and M.sha(self.lock_path)==approved_lock_sha,'exact root-approved run lock required');self.lock_sha=approved_lock_sha;self.lock=M.read(self.lock_path)
        M.ensure(self.lock['format']=='v73-closed-loop-run-lock-v1' and self.lock['source_sha256']==source_hashes(),'run lock/evaluator source mismatch')
        self.view_path=Path(view_path).resolve();view,self.plans=role_view(self.view_path,self.lock['view_sha256'],self.lock['phase'],self.lock['parent_manifest_sha256']);M.ensure(view['view_lock_sha256']==self.lock['view_lock_sha256'] and view['parent_manifest_lock']==self.lock['parent_manifest_lock'],'view lock mismatch')
        self.notebooks={'v71':Path(v71).resolve(),'v73':Path(v73).resolve()};self.pins={k:M.sha(v) for k,v in self.notebooks.items()};M.ensure(self.pins==self.lock['notebook_sha256'] and self.pins['v71']==V71_SHA,'exact e119/template source changed')
        self.classes={};self._busy=False
        # All actual simulator imports lazy after exact approval.
        sys.path[:0]=[str(self.repo),str(self.data)]
        from Co_Kaggle.g8.rl.common import simulator as sim
        from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
        from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
        self.sim=sim;self.energy_type=SimulatorEnergy;self.metadata=create_building_meta_data;self.load_env=load_hybrid_environment
    def _plan(self,case,steps,requested_phase):
        ident=case if isinstance(case,str) else case['id'];M.ensure(requested_phase==self.lock['phase'] and ident in self.lock['permitted_case_ids'] and ident in self.plans,'case/phase not approved');p=self.plans[ident];M.ensure(isinstance(case,str) or case==p,'case metadata changed')
        n=p['steps'] if steps is None else int(steps);M.ensure(0<n<=min(p['steps'],self.lock['max_steps']),'prefix exceeds locked horizon')
        if requested_phase=='smoke' or self.lock.get('purpose')=='known_fit_integration_smoke':M.ensure(n==SMOKE_STEPS,'smoke must run exact 144')
        if requested_phase=='acceptance':M.ensure(n==FULL_STEPS,'acceptance must run exact 8640')
        return p,n
    def _policy(self,variant,theta,meta,spec):
        M.ensure(variant in VARIANTS,'unknown controller variant');key='v71' if variant=='v71' else 'v73';M.ensure(M.sha(self.notebooks[key])==self.pins[key],'notebook changed')
        cls=self.classes.get(key)
        if cls is None:cls=self.sim.load_controller(71 if key=='v71' else 73,path=self.notebooks[key]);self.classes[key]=cls
        if variant=='v71':M.ensure(theta is None,'native baseline must not receive weights')
        else:
            v=model.validate_theta(theta);d=model.theta_digest(v)
            if self.lock['phase']!='train' or self.lock.get('purpose')=='known_fit_integration_smoke':M.ensure(d==self.lock['theta_sha256'],'frozen candidate theta differs')
            model.set_controller_weights(cls,v,enabled=variant=='v73')
        policy=cls(meta,spec)
        if variant!='v71':
            actor=policy.actor;M.ensure(hasattr(actor,'_v73_theta'),'integrated actor has no copied immutable theta');copy=np.asarray(actor._v73_theta)
            M.ensure(model.theta_digest(copy)==model.theta_digest(v) and not copy.flags.writeable,'actor did not copy immutable weights before episode')
            M.ensure(hasattr(actor,'_v73_active') and (variant=='v73' or not bool(actor._v73_active)),'disabled actor still active')
        return policy
    def evaluate(self,theta,case,steps=None,*,variant='v73',requested_phase='train',out=None,trace=False):
        M.ensure(not self._busy,'one evaluator instance cannot run concurrent weights/env');self._busy=True
        try:return self._evaluate(theta,case,steps,variant,requested_phase,out,trace)
        finally:self._busy=False
    def _evaluate(self,theta,case,steps,variant,requested_phase,out,trace):
        p,n=self._plan(case,steps,requested_phase);M.ensure(variant in VARIANTS,'unknown variant');M.ensure(variant!='v73_disabled' or requested_phase=='smoke' or self.lock.get('purpose')=='known_fit_integration_smoke','disabled variant limited to integration smoke')
        if requested_phase=='acceptance':M.ensure(out is not None,'acceptance requires one-use distinct output receipt')
        if trace:M.ensure(out is not None,'trace requires output directory')
        d=Path(out).resolve() if out else None
        if d:d.mkdir(parents=True,exist_ok=False);M.write(d/'launch.json',{'case':p['id'],'variant':variant,'phase':requested_phase,'steps':n,'lock_sha256':self.lock_sha,'theta_sha256':model.theta_digest(theta) if theta is not None else None})
        cfg=Path(p['config_path']).resolve();M.ensure(M.sha(cfg)==p['config_sha256'] and Path(p['data_root']).resolve()==self.data,'generated config/data source changed')
        assets=p['input_hashes'];M.ensure(bool(assets),'explicit generated assets required')
        for name,pin in assets.items():M.ensure(M.sha(name)==pin,'scenario input changed')
        generator=Path(p['generator_module_dir']).resolve() if p['generator_module_dir'] else None
        generator_sources={}
        if generator is not None:
            M.ensure(generator.is_dir(),'generator module directory missing')
            generator_sources={Path(k).stem:(Path(k).resolve(),v) for k,v in assets.items() if Path(k).suffix=='.py' and Path(k).resolve().parent==generator}
            M.ensure(bool(generator_sources),'custom occupancy module must have exact source pin')
            for k,(gp,gh) in generator_sources.items():
                if k in sys.modules:
                    actual=Path(sys.modules[k].__file__).resolve();M.ensure(actual==gp and M.sha(actual)==gh,'cached custom occupancy module is not pinned source')
            sys.path.insert(0,str(generator))
        random.seed(p['seed']);np.random.seed(p['seed']);startwall=time.monotonic();metrics=M.TrajectoryMetrics();meter=self.energy_type();buffer=[];env=None;all_actions=[];cont_rows=[];disc_rows=[];count_hash=hashlib.sha256();trace_rows=[];truth_history=[];storage_rows=[];lat=[];native_storage_checks=0;overlap=0;immutable_selected_theta_checks=0
        try:
            with self.sim.simulator_working_directory(self.data):
                env=self.load_env(cfg);env.metrics_path=None
                for name,(gp,gh) in generator_sources.items():
                    imported=sys.modules.get(name);M.ensure(imported is not None and Path(imported.__file__).resolve()==gp and M.sha(gp)==gh,'Gin loaded wrong or missing custom occupancy source')
                norm=float(env.occupancy_normalization_constant);M.ensure(norm==0.,'unscaled gateway aggregate required by exact generated role')
                configured=int(env._num_timesteps_in_episode);M.ensure(configured>=n,'sim configured horizon too short')
                if requested_phase=='acceptance':M.ensure(configured==FULL_STEPS,'configured acceptance must be 8640')
                meta=self.metadata(env,Path(p['building_metadata_dir']));spec=env.action_spec();policy=self._policy(variant,theta,meta,spec);b,names=actual_room_names(policy,p);R=len(names);reward_orig=env.get_reward_info_and_response;env.get_reward_info_and_response=capture_reward(reward_orig,buffer)
                with PassiveOccupancy(env,names) as passive:
                    obs,_=env.reset();buffer.clear();start=stamp(p['start']);M.ensure(stamp(env.building.current_timestamp)==start,'scenario start differs');terminated=truncated=False;final_room_temp=None
                    for t in range(n):
                        clock=stamp(env.building.current_timestamp);M.ensure(clock==start+pd.Timedelta(minutes=5*t)==passive.saved['clock'],'decision timestamp alignment');prior=dict(passive.saved)
                        at=time.monotonic();action=self.sim.validate_action(policy.get_action(obs),spec);lat.append(time.monotonic()-at);ah=actual_command_hash(action);all_actions.append(ah)
                        if variant!='v71':
                            # V71 may replace a speculative actor by deepcopy
                            # rollback. Verify the selected actual actor never
                            # changed this trajectory's frozen weights.
                            selected=np.asarray(policy.actor._v73_theta);M.ensure(model.theta_digest(selected)==model.theta_digest(theta) and not selected.flags.writeable,'selected actor mutated or lost theta immutability after dispatch/rollback')
                            expected_active=bool(variant=='v73' and np.any(np.asarray(theta)[model.HEAD_MASK]));M.ensure(bool(policy.actor._v73_active)==expected_active,'selected actor changed enabled/head activation state');immutable_selected_theta_checks+=1
                        ss=storage_snapshot(policy,b,obs,action);storage_rows.append(ss);native_storage_checks+=int(ss['recorded'])
                        # Read private cached room labels AFTER action is chosen.
                        y=np.asarray([prior['labels'][r] for r in names],float);M.ensure(int_labels(y) and y.sum()==prior['count'],'actual current room labels do not reconcile')
                        public=b._value(obs,b.fields.get('num_occupants'));M.ensure(np.isfinite(public) and abs(public-y.sum())<1.e-4,'raw gateway aggregate does not reconcile')
                        count_hash.update(str(clock).encode()+b'\0');count_hash.update(y.astype('<f8').tobytes())
                        obs2,reward_value,terminated,truncated,_=env.step(action);M.ensure(len(buffer)==1,'official reward callback may only run once');info,rs=buffer.pop();M.ensure(not (terminated or truncated) or t+1==n,'episode stopped before requested horizon')
                        zones={k:(float(v.average_occupancy),float(v.zone_air_temperature),float(v.heating_setpoint_temperature),float(v.cooling_setpoint_temperature)) for k,v in info.zone_reward_infos.items()};M.ensure(set(zones)==set(names),'reward room mapping differs');future=np.asarray([zones[r][0] for r in names]);M.ensure(int_labels(future) and stamp(info.start_timestamp.ToJsonString())==clock+pd.Timedelta(minutes=5) and stamp(info.end_timestamp.ToJsonString())==clock+pd.Timedelta(minutes=10),'reward occupancy label timing')
                        if t>=2:M.ensure(np.array_equal(truth_history[-2],y),'exact reward/current t+2 count alignment');overlap+=1
                        truth_history.append(future)
                        loss=self.sim.weighted_losses(rs.normalized_productivity_regret,rs.normalized_energy_cost,rs.normalized_carbon_emission,env.reward_function.weights);M.ensure(math.isfinite(float(reward_value)) and math.isclose(M.fsum(loss.values()),-float(reward_value),abs_tol=1e-8,rel_tol=1e-7),'official scalar/weighted terms differ');meter.update(info);row,op=metrics.update(t,env.building.current_timestamp.date().isoformat(),info.end_timestamp.ToJsonString(),ah,float(reward_value),loss,zones)
                        final_room_temp=np.asarray([zones[r][1] for r in names],float)
                        if trace:
                            cont_rows.append(action['continuous_action'].copy());disc_rows.append(action['discrete_action'].copy());trace_rows.append({'decision_time':str(clock),'count_now':y,'count_action':future,'reported_airflow_m3s':np.asarray([info.zone_reward_infos[r].air_flow_rate for r in names],float),'room_temperature_K':final_room_temp.copy(),'comfort_low_K':np.asarray([zones[r][2] for r in names]),'comfort_high_K':np.asarray([zones[r][3] for r in names]),'weighted_terms':np.asarray([loss[k] for k in M.METRIC_KEYS]),'opening':op})
                        obs=obs2
                        if d and (t+1)%144==0:M.write(d/'progress.json',{'case':p['id'],'variant':variant,'phase':requested_phase,'steps':t+1,'elapsed_s':time.monotonic()-startwall})
                    end=stamp(env.building.current_timestamp);s=policy.storage_safety;terminal_tank=b._value(obs,b.fields.get('hws_supply_water_temperature_sensor'));response=getattr(policy.actor,'response',None);slab=getattr(response,'slab_temp',None)
                    inv={'terminal_measured_tank_K':safe_json(terminal_tank),'terminal_storage_reference_K':safe_json(getattr(s,'reference',None)),'terminal_measured_minus_storage_reference_K':safe_json(float(terminal_tank)-float(s.reference)) if terminal_tank is not None and s.reference is not None and np.isfinite([terminal_tank,s.reference]).all() else None,'terminal_reward_room_temperature_K':{k:float(v) for k,v in zip(names,final_room_temp)},'terminal_actor_learned_slab_temperature_K':safe_json(slab),'scope':'Temperature state/inventory proxy only; no unverified tank mass/thermal-energy conversion.'}
                    stats=actor_stats(policy);storage_report=safe_json(s.report());metadata_digest=M.state_digest(meta)
                    if variant!='v71':
                        expected={'supported_calls','unsupported_calls','storage_gap_abstention','target_rooms','recovery_target_rooms','proposal_rows','eligible_resource_alternatives','candidate_changes','proposal_selected'};M.ensure('policy.v73_statistics' in stats and expected.issubset(stats['policy.v73_statistics']),'integrated V73 diagnostics missing')
                env.get_reward_info_and_response=reward_orig
            kwh=meter.report();M.ensure(all(v is not None and math.isfinite(v) and v>=0 for v in kwh.values()),'unsupported modeled raw actual energy meter');report={'scenario':p['id'],'split':requested_phase,'purpose':self.lock.get('purpose',requested_phase),'variant':variant,'steps':n,'full_episode':n==FULL_STEPS and configured==FULL_STEPS,'configured_steps':configured,'terminated':bool(terminated),'truncated':bool(truncated),'building_group':p['building_group'],'weather_group':p['weather_group'],'climate_group':p['climate_group'],'seed':p['seed'],'occupancy_seed':p['occupancy_seed'],'convection_seed':p['convection_seed'],'role_view_sha256':self.lock['view_sha256'],'run_lock_sha256':self.lock_sha,'source_sha256':self.pins['v71' if variant=='v71' else 'v73'],'evaluator_source_sha256':source_hashes(),'theta_sha256':model.theta_digest(theta) if theta is not None else None,'config_sha256':p['config_sha256'],'input_sha256':assets,'building_metadata_digest':metadata_digest,'start':str(start),'end':str(end),'actual_observation_occupancy_normalizer':norm,'current_room_occupancy_and_time_sha256':count_hash.hexdigest(),'actual_room_label_overlap_t_plus2_checks':overlap,'action_step_sha256':all_actions,'immutable_selected_theta_checks':immutable_selected_theta_checks,'raw_kwh':kwh,'total_raw_kwh':kwh['gas_boiler']+kwh['electric_total'],'terminal_inventory':inv,'v71_storage_guard_report':storage_report,'storage_verified_emitted_command_ticks':native_storage_checks,'storage_modified_ticks':sum(int(x['modified']) for x in storage_rows),'storage_max_measured_reference_gap_K':max([x['actual_reference_gap_K'] for x in storage_rows if x['actual_reference_gap_K'] is not None],default=None),'v73_actor_diagnostics':stats,'controller_latency_seconds':{'median':float(np.median(lat)),'p95':float(np.percentile(lat,95)),'max':float(max(lat))},'elapsed_s':time.monotonic()-startwall,**metrics.report(n)}
            if trace:
                x={k:np.stack([z[k] for z in trace_rows]) for k in trace_rows[0]};x.update(final_continuous_action=np.stack(cont_rows),final_discrete_action=np.stack(disc_rows),room_names=np.asarray(names));np.savez_compressed(d/'trace.npz',**x);report['trace_sha256']=M.sha(d/'trace.npz')
            if d:M.write(d/'receipt.json',report)
            return report
        finally:
            if env is not None:env.close()
            if generator is not None:
                try:sys.path.remove(str(generator))
                except ValueError:pass


def compare_pair(candidate,baseline,*,expected_lock_sha,min_relative_loss_reduction=0.,require_raw_energy_nonincrease=False):
    """Strict identical-scenario comparison. No epsilon for physical tails.

    This function is a diagnostic gate for one paired prefix or full episode,
    never by itself a generalization/promotion decision. Exact action sequence
    matching and changed decisions are reported independent of score changes.
    """
    M.ensure(isinstance(expected_lock_sha,str) and len(expected_lock_sha)==64 and all(x in '0123456789abcdef' for x in expected_lock_sha) and candidate['run_lock_sha256']==baseline['run_lock_sha256']==expected_lock_sha and candidate['evaluator_source_sha256']==baseline['evaluator_source_sha256'],'comparison not on explicit approved lock/evaluator')
    for k in ('scenario','split','steps','configured_steps','building_group','weather_group','climate_group','seed','occupancy_seed','convection_seed','role_view_sha256','run_lock_sha256','config_sha256','input_sha256','building_metadata_digest','start','end','actual_observation_occupancy_normalizer','current_room_occupancy_and_time_sha256','occupancy_and_time_sha256','actual_room_label_overlap_t_plus2_checks'):
        M.ensure(candidate[k]==baseline[k],f'unpaired comparison {k}')
    M.ensure(baseline['variant']=='v71' and candidate['variant'] in ('v73','v73_disabled'),'incorrect comparator roles')
    M.ensure(len(candidate['action_step_sha256'])==len(baseline['action_step_sha256'])==candidate['steps'],'action digest count mismatch');changed=sum(a!=b for a,b in zip(candidate['action_step_sha256'],baseline['action_step_sha256']))
    key=lambda r:[(q['day'],q['start_step'],q['actual_steps_recorded']) for q in r['opening_windows']];M.ensure(key(candidate)==key(baseline),'unpaired opening windows')
    tails=M.tails_no_worse(candidate,baseline,tol=0.0)
    # Compare external V71 storage transaction flags without masking any
    # new fault/unverified episode. Missing support never counts as pass.
    a=candidate['v71_storage_guard_report'];b=baseline['v71_storage_guard_report'];required=('fault_latched','unverified_steps','outstanding_unverified');available=all(k in a and k in b and a[k] is not None and b[k] is not None for k in required)
    guard_ok=bool(available and not a['fault_latched'] and not a['outstanding_unverified'] and int(a['unverified_steps'])<=int(b['unverified_steps']))
    change={k:float(candidate[k])-float(baseline[k]) for k in ('loss','energy','carbon','comfort','total_raw_kwh')};loss_gain=1.-candidate['loss']/baseline['loss'] if baseline['loss']>0 else None
    gate=bool(changed>0 and loss_gain is not None and loss_gain>=min_relative_loss_reduction and change['energy']<0 and change['carbon']<0 and change['comfort']<=0 and not tails and guard_ok and (not require_raw_energy_nonincrease or change['total_raw_kwh']<=0))
    exact_parity=bool(changed==0 and candidate['reward_sha256']==baseline['reward_sha256'] and change==dict.fromkeys(change,0.) and candidate['room_tail']==baseline['room_tail'] and candidate['opening_tail']==baseline['opening_tail'] and candidate['v71_storage_guard_report']==baseline['v71_storage_guard_report'])
    return {'scenario':candidate['scenario'],'phase':candidate['split'],'steps':candidate['steps'],'full_episode':bool(candidate['full_episode'] and baseline['full_episode']),'changed_gateway_actions':changed,'exact_action_reward_room_storage_parity':exact_parity,'candidate_relative_loss_reduction':loss_gain,'delta':change,'strict_tail_failures':tails,'storage_guard_available':available,'storage_guard_pass':guard_ok,'candidate_strict_paired_gate':gate,'scope':'full paired research episode only' if candidate['full_episode'] else 'prefix/smoke only, not full acceptance'}


def compare_panel(candidate_receipts,baseline_receipts,lock,*,expected_lock_sha,require_complete=True):
    """Equal-case weights, exact independent/validation checkpoint/role pins.
    FIT may pass a deliberately predeclared subset for a parameter-search
    block. Acceptance always requires all full 8640-step registered cases.
    Energy/carbon both lower on the mean, discomfort and exact tails never
    worsen in any individual case; no tolerances or size-weighted masking.
    """
    M.ensure(lock['format']=='v73-closed-loop-run-lock-v1' and isinstance(expected_lock_sha,str) and len(expected_lock_sha)==64 and all(x in '0123456789abcdef' for x in expected_lock_sha),'wrong run lock/digest')
    cc={q['scenario']:q for q in candidate_receipts};bb={q['scenario']:q for q in baseline_receipts}
    M.ensure(len(cc)==len(candidate_receipts) and len(bb)==len(baseline_receipts) and set(cc)==set(bb) and bool(cc),'incomplete/duplicate pairing')
    allowed=set(lock['permitted_case_ids']);M.ensure(set(cc)<=allowed,'case outside locked role')
    if require_complete or lock['phase']=='acceptance':M.ensure(set(cc)==allowed,'complete predeclared panel required')
    theta_set={q['theta_sha256'] for q in cc.values()};M.ensure(len(theta_set)==1,'mixed candidate weights across panel')
    if lock['theta_sha256'] is not None and (lock['phase']!='train' or lock.get('purpose')=='known_fit_integration_smoke'):M.ensure(theta_set=={lock['theta_sha256']},'wrong frozen candidate checkpoint')
    rows=[]
    for ident in sorted(cc):
        c,b=cc[ident],bb[ident];M.ensure(c['run_lock_sha256']==b['run_lock_sha256']==expected_lock_sha and c['evaluator_source_sha256']==b['evaluator_source_sha256']==lock['source_sha256'] and c['split']==b['split']==lock['phase'] and c['source_sha256']==lock['notebook_sha256']['v73'] and b['source_sha256']==lock['notebook_sha256']['v71'] and c['role_view_sha256']==b['role_view_sha256']==lock['view_sha256'],'panel source/role/approved lock differs')
        if lock['phase']=='acceptance':M.ensure(c['steps']==b['steps']==FULL_STEPS and c['full_episode'] and b['full_episode'],'independent must be complete 8640')
        pair=compare_pair(c,b,expected_lock_sha=expected_lock_sha);rows.append({'case':ident,'candidate':{k:c[k] for k in ('loss','energy','carbon','comfort','total_raw_kwh')},'baseline':{k:b[k] for k in ('loss','energy','carbon','comfort','total_raw_kwh')},**pair})
    keys=('loss','energy','carbon','comfort','total_raw_kwh');means={k:{'candidate':float(np.mean([r['candidate'][k] for r in rows])),'baseline':float(np.mean([r['baseline'][k] for r in rows]))} for k in keys};loss=means['loss'];gain=1.-loss['candidate']/loss['baseline'] if loss['baseline']>0 else None
    mean_EC=all(means[k]['candidate']<means[k]['baseline'] for k in ('energy','carbon'));every_case_safe=all(r['delta']['comfort']<=0 and not r['strict_tail_failures'] and r['storage_guard_pass'] for r in rows);changes=sum(r['changed_gateway_actions'] for r in rows);target=lock['min_relative_loss_reduction'];passed=bool(gain is not None and gain>=target and mean_EC and every_case_safe and changes>0)
    return {'phase':lock['phase'],'approved_run_lock_sha256':expected_lock_sha,'purpose':lock.get('purpose'),'case_count':len(rows),'complete_role':set(cc)==allowed,'full_episode_panel':all(r['full_episode'] for r in rows),'equal_case_means':means,'loss_reduction':gain,'required_reduction':target,'lower_mean_energy_and_carbon':mean_EC,'all_case_discomfort_tails_storage_no_regression':every_case_safe,'actual_changed_gateway_actions':changes,'panel_strict_gate':passed,'qualification_scope':'full independent local panel only' if lock['phase']=='acceptance' else 'FIT/CAL/smoke diagnostic only, never full independent qualification','cases':rows}

def cli():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);f=sub.add_parser('freeze');r=sub.add_parser('run');c=sub.add_parser('compare');z=sub.add_parser('compare-panel')
    for q in (f,r):
        for k in ('role-view','v71','v73'):q.add_argument('--'+k,type=Path,required=True)
        q.add_argument('--checkpoint',type=Path);q.add_argument('--out',type=Path,required=True)
    f.add_argument('--role-view-sha',required=True);f.add_argument('--phase',choices=('train','calibration','smoke','acceptance'),required=True);f.add_argument('--parent-manifest-sha');f.add_argument('--case',action='append');f.add_argument('--max-steps',type=int);f.add_argument('--root-approved-metadata',action='store_true');f.add_argument('--known-fit-smoke',action='store_true');f.add_argument('--minimum-reduction',type=float,default=.10)
    r.add_argument('--repo',type=Path,required=True);r.add_argument('--lock',type=Path,required=True);r.add_argument('--approved-lock-sha',required=True);r.add_argument('--root-approved-run',action='store_true');r.add_argument('--phase',choices=('train','calibration','smoke','acceptance'),required=True);r.add_argument('--case',required=True);r.add_argument('--variant',choices=VARIANTS,required=True);r.add_argument('--steps',type=int);r.add_argument('--trace',action='store_true')
    c.add_argument('--candidate',type=Path,required=True);c.add_argument('--baseline',type=Path,required=True);c.add_argument('--minimum-reduction',type=float,default=0.);c.add_argument('--approved-lock-sha',required=True);c.add_argument('--out',type=Path,required=True)
    z.add_argument('--candidate',type=Path,action='append',required=True);z.add_argument('--baseline',type=Path,action='append',required=True);z.add_argument('--lock',type=Path,required=True);z.add_argument('--approved-lock-sha',required=True);z.add_argument('--authorized-fit-subset',action='store_true');z.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.command=='freeze':create_run_lock(a.role_view,a.role_view_sha,a.phase,a.v71,a.v73,a.out,parent_manifest_sha=a.parent_manifest_sha,case_ids=a.case,max_steps=a.max_steps,checkpoint=a.checkpoint,known_fit_smoke=a.known_fit_smoke,min_relative_loss_reduction=a.minimum_reduction,explicit_metadata_authorization=a.root_approved_metadata);print('run lock',M.sha(a.out))
    elif a.command=='run':
        t=model.load_checkpoint(a.checkpoint,parent_sha256=V71_SHA) if a.variant!='v71' else None;M.ensure(a.variant=='v71' or a.checkpoint is not None,'candidate checkpoint required for CLI');e=V73Evaluator(a.repo,a.role_view,a.v71,a.v73,lock_path=a.lock,approved_lock_sha=a.approved_lock_sha,root_approved=a.root_approved_run);q=e.evaluate(t,a.case,a.steps,variant=a.variant,requested_phase=a.phase,out=a.out,trace=a.trace);print(json.dumps({k:q[k] for k in ('scenario','variant','steps','loss','energy','carbon','comfort')}))
    elif a.command=='compare':
        v=compare_pair(M.read(a.candidate),M.read(a.baseline),expected_lock_sha=a.approved_lock_sha,min_relative_loss_reduction=a.minimum_reduction);M.write(a.out,v);print('paired comparison',M.sha(a.out))
    else:
        M.ensure(M.sha(a.lock)==a.approved_lock_sha,'panel lock mismatch');lock=M.read(a.lock);M.ensure(not a.authorized_fit_subset or lock['phase']=='train','subset allowed only FIT');v=compare_panel([M.read(p) for p in a.candidate],[M.read(p) for p in a.baseline],lock,expected_lock_sha=a.approved_lock_sha,require_complete=not a.authorized_fit_subset);M.write(a.out,v);print('panel comparison',M.sha(a.out))
if __name__=='__main__':cli()

