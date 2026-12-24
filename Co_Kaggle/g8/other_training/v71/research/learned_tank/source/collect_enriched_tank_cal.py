"""Dedicated V71 exact-e119 factual collection, supplemental fresh ATL CAL-only.
Passive selected native/issued action, causal physical gateway features and
physical/meter label capture; no per-room occupancy label hook. No policy
change, interventions, extra simulator calls/reads that advance RNG, FIT or
independent data. Separate process per immutable scenario.
"""
from pathlib import Path
import argparse,fcntl,hashlib,json,math,os,random,re,sys,time
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
REPO=Path(os.environ['CO_AMAP_REPO']).resolve();DATA=REPO/'Co_Kaggle/g8/competition_material/Data'
sys.path[:0]=[str(HERE),str(DATA),str(REPO)]
from spec import ROOM_FEATURES,GLOBAL_FEATURES
from features_physical import capture_predict_inputs,finish_prediction,static_actor_mapping,features_from_actor,previous_commands
from tank_physical_capture import TankPhysicalCapture,SCALAR_KEYS,ROOM_KEYS
from Co_Kaggle.g8.rl.common import simulator as sim
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
PARENT='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
PANEL='cadaef15a5ee6aedcd78edc055e77b62ed3b232a2fb238adf262a64cdd5451bc'
PANEL_LOCK='2b65a8458a3dc9b4a5850f0aa12bbb4e26ae04f79a0e3d6f44b82394444e42b1'
VIEW='3b3fa53e8e5bce5f0850f002145e1539f89ac13adb2e57253bb1c5bab0e7508a'
VIEW_LOCK='5ece4d6698587803e580b370966ce7a81dfac22250a9cc8ad1b3d186283036db'
IDS=tuple(f'tank-cal{i:02}' for i in range(1,5))
FEATURE_HASHES={'spec.py':'9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334','features_physical.py':'4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178'}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(x):
 t=pd.Timestamp(x)
 return t.tz_convert('UTC') if t.tzinfo else t.tz_localize('UTC')
def ac_copy(a):
 return {k:np.asarray(v).copy() for k,v in a.items()}
def ac_sha(a):
 return hashlib.sha256(a['continuous_action'].tobytes()+a['discrete_action'].tobytes()).hexdigest()

def collect(plan,manifest,source,out,lock):
 n=plan['steps'];R=plan['num_rooms'];assert plan['id'] in IDS and plan['split']=='calibration' and n==1728 and plan in manifest['plans']
 assert sha(source)==PARENT
 cfg=Path(plan['config_path']);assert sha(cfg)==plan['config_sha256']
 for name,h in plan['input_hashes'].items():assert sha(name)==h,(name,'locked input changed')
 assert str(DATA.resolve())==str(Path(plan['data_root']).resolve())
 if plan['generator_module_dir'] is not None:sys.path.insert(0,str(plan['generator_module_dir']))
 feature_sources={k:sha(HERE/k) for k in FEATURE_HASHES};assert feature_sources==FEATURE_HASHES
 assert sha(HERE/'tank_physical_capture.py')==lock['sources']['tank_physical_capture.py']
 run_cfg=out/'config.gin';run_cfg.write_bytes(cfg.read_bytes());assert sha(run_cfg)==plan['config_sha256']
 os.chdir(DATA);np.random.seed(plan['seed']);random.seed(plan['seed'])
 start=time.monotonic();env=load_hybrid_environment(run_cfg);env.metrics_path=None
 meta=create_building_meta_data(env,Path(plan['building_metadata_dir']));spec=env.action_spec();cls=sim.load_controller(71,path=source);p=cls(meta,spec);ac=p.actor;b=p.baseline
 rev={i:k for k,i in b.fields.items()};names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1) for u in b.ahus for z in u['zones']]
 assert len(names)==R and len(b.ahus)==plan['num_ahus'] and len(set(names))==R
 area,ahu_index=static_actor_mapping(ac,b)
 valve_indices=[z['valve'] for u in b.ahus for z in u['zones']]
 assert len(valve_indices)==R
 # The V71 final outer wrapper calls its immediate native policy parent;
 # capture every return and identity. On speculative rollback/redrive only
 # the LAST selected final actor's native action and features enter a row.
 owner=next(k for k in cls.__mro__[1:] if 'get_action' in k.__dict__);native_get=owner.__dict__['get_action'];native_calls=[]
 def get_hook(self,obs):
    result=native_get(self,obs)
    native_calls.append((self.actor,ac_copy(result)))
    return result
 owner.get_action=get_hook
 # Existing reward routine invoked naturally exactly once per actual step.
 # Capture object for physical hook only; never read occupancy truth.
 native_reward=env.get_reward_info_and_response;rbuf=[]
 def reward_hook(*a,**k):
    rr=native_reward(*a,**k);rbuf.append(rr);return rr
 env.get_reward_info_and_response=reward_hook
 resp_cls=cls.__init__.__globals__['AdaptiveMaterialZoneResponse'];prev_predict=resp_cls.predict;pr={}
 def pred_hook(self,temperature,*,outdoor=None,skip_adapt=False):
    pr.clear();pr.update(capture_predict_inputs(self,skip_adapt));pr['_response']=self
    result=prev_predict(self,temperature,outdoor=outdoor,skip_adapt=skip_adapt);finish_prediction(pr,result,R);return result
 resp_cls.predict=pred_hook
 tp_owner=next(k for k in type(ac).mro() if 'targets' in k.__dict__ and getattr(k,'targets') is not None);native_targets=tp_owner.__dict__['targets']
 feats={};acts=[];target_calls=[];previous_count=np.nan;obs=None
 def targets(self,baseline,now,soon,people):
    assert pr.get('_response') is self.response,'pre-target response identity mismatch'
    X,G=features_from_actor(self,baseline,obs,now,soon,people,pr,previous_count,acts,(area,ahu_index))
    target_calls.append(self)
    physical=baseline._value(obs,baseline.fields.get('hws_supply_water_temperature_sensor'))
    assert np.isfinite(physical) and float(G[6])==np.float32(physical)
    low,high=native_targets(self,baseline,now,soon,people)
    feats.update(_actor=self,_response=self.response,X=X,G=G,virtual_tank=float(self.ctx_tank),low=np.asarray(low,float).copy(),high=np.asarray(high,float).copy(),native_ctx_now=bool(self.ctx_now),native_ctx_empty=bool(self.ctx_empty),native_ctx_eod=bool(self.ctx_eod_off))
    return low,high
 tp_owner.targets=targets
 # The passive physical helper only exposes already-solved equipment states,
 # naturally executed thermal meter callbacks, and exact pre/post inventory.
 obs,_=env.reset();rbuf.clear();sim_start=stamp(plan['start']);building=env.building;assert stamp(building.current_timestamp)==sim_start
 physical_capture=TankPhysicalCapture(env,room_names=names)
 norm=float(env.occupancy_normalization_constant);assert norm==0.
 native_func=cls.__init__.__globals__['_v71_native'];flow_func=cls.__init__.__globals__['_v71_decode_flow']
 rows=[];physical_rows=[];identity_checks=history_checks=tank_checks=issued_checks=0;rollbacks=0
 for t in range(n):
    clock=stamp(building.current_timestamp);actual_clock=pd.Timestamp(building.current_timestamp);assert clock==sim_start+pd.Timedelta(minutes=5*t)
    raw_now=b._value(obs,b.fields.get('comfort_mode_now'));raw_soon=b._value(obs,b.fields.get('comfort_mode_soon'))
    assert raw_now in (0.,1.) and raw_soon in (0.,1.)
    native_calls.clear();target_calls.clear();feats.clear();pr.clear();old_actor=p.actor
    # Public raw observation copied before native can virtualize tank.
    raw_obs=np.asarray(obs).copy()
    a=sim.validate_action(p.get_action(obs),spec);live=p.actor
    assert native_calls and target_calls and native_calls[-1][0] is live and target_calls[-1] is live and feats['_actor'] is live and feats['_response'] is live.response and pr['_response'] is live.response,'discarded native branch cannot enter dataset'
    identity_checks+=1;rollbacks+=int(live is not old_actor)
    native=sim.validate_action(native_calls[-1][1],spec)
    X,G=feats['X'],feats['G'];assert X.shape==(R,len(ROOM_FEATURES)) and G.shape==(len(GLOBAL_FEATURES),)
    physical=b._value(raw_obs,b.fields.get('hws_supply_water_temperature_sensor'));assert np.isfinite(physical) and np.float32(physical)==float(G[6]);tank_checks+=1
    goal=actual_clock.hour+actual_clock.minute/60.;g_hour=float(G[4]);assert min(abs(g_hour-goal),abs(g_hour-goal+24),abs(g_hour-goal-24))<1.e-3 and int(G[5])==actual_clock.weekday()
    assert abs(float(G[0])-float(G[-1]))<1.e-4 and G[0]>=0.
    for lag,offset in ((1,25),(2,34)):
        h=np.stack(previous_commands(b,acts,lag),axis=-1).astype('float32')
        assert np.array_equal(X[:,offset:offset+9],h,equal_nan=True);history_checks+=1
    storage=p.storage_safety.previous;assert storage is not None
    c,d=a['continuous_action'],a['discrete_action'];nc,nd=native['continuous_action'],native['discrete_action']
    nflow=flow_func(nc,b.water_pressure,valve_indices)*float(nd[b.water_run]);eflow=flow_func(c,b.water_pressure,valve_indices)*float(d[b.water_run])
    nt=native_func(nc[b.water_supply],310.,350.);et=native_func(c[b.water_supply],310.,350.)
    assert abs(float(storage['actual'])-physical)<1.e-4 and float(storage['issued'])==et and float(storage['native'])==nt,'stored native/issued command mismatch'
    issued_checks+=1
    # Physical hook activates only for natural env.step. No extra solver step.
    physical_capture.before_step(physical_gateway_tank_K=float(physical))
    obs2,rw,terminated,truncated,_=env.step(a);assert not terminated and not truncated and len(rbuf)==1
    info,reward_response=rbuf.pop();phy=physical_capture.after_step(info)
    assert isinstance(phy,dict) and tuple(phy)==SCALAR_KEYS+ROOM_KEYS
    assert all(np.isfinite(phy[k]) for k in SCALAR_KEYS)
    assert all(np.asarray(phy[k]).shape==(R,) and np.isfinite(phy[k]).all() for k in ROOM_KEYS)
    physical_rows.append(phy)
    post_clock=stamp(building.current_timestamp);assert post_clock==clock+pd.Timedelta(minutes=5)
    reward_start=stamp(info.start_timestamp.ToJsonString());reward_end=stamp(info.end_timestamp.ToJsonString());assert reward_start==clock+pd.Timedelta(minutes=5) and reward_end==clock+pd.Timedelta(minutes=10)
    physical_after=b._value(obs2,b.fields.get('hws_supply_water_temperature_sensor'))
    assert abs(float(phy['physical_tank_pre_K'])-float(physical))<=2.*float(np.spacing(np.float32(350.)))
    assert abs(float(phy['physical_tank_post_K'])-float(physical_after))<=2.*float(np.spacing(np.float32(350.)))
    assert abs(float(phy['physical_water_target_K'])-et)<=2.*float(np.spacing(np.float32(350.)))
    # Every current raw gateway feature before env.step; physical labels
    # and reward/meter observations after, kept in separate fields.
    rows.append(dict(X=X,global_X=G,raw_schedule=np.asarray([raw_now,raw_soon],np.float32),raw_public_observation=raw_obs,
        decision_time=actual_clock.isoformat(),simulation_clock_after=post_clock.isoformat(),reward_start=reward_start.isoformat(),reward_end=reward_end.isoformat(),
        native_continuous_action=nc.copy(),native_discrete_action=nd.copy(),actual_continuous_action=c.copy(),actual_discrete_action=d.copy(),native_action_sha=ac_sha(native),actual_action_sha=ac_sha(a),
        native_flow=np.asarray(nflow,float),actual_requested_flow=np.asarray(eflow,float),native_active=bool(np.any(nflow>0)),actual_requested_active=bool(np.any(eflow>0)),
        native_target_K=nt,actual_issued_target_K=et,physical_tank_before_K=physical,physical_tank_after_K=physical_after,selected_virtual_tank_K=feats['virtual_tank'],
        native_target_calls=len(target_calls),native_action_calls=len(native_calls),selected_actor_replaced=bool(live is not old_actor),storage_modified=bool(storage['modified']),storage_reference_K=float(storage['reference']),storage_gap_K=float(storage['gap']),
        storage_rise_K_tick=float(storage['rates'][0]) if storage['rates'] is not None else np.nan,storage_fall_K_tick=float(storage['rates'][1]) if storage['rates'] is not None else np.nan,
        native_ctx_now=feats['native_ctx_now'],native_ctx_empty=feats['native_ctx_empty'],native_ctx_eod=feats['native_ctx_eod'],native_target_low_K=feats['low'],native_target_high_K=feats['high']))
    previous_count=G[0];acts.append((c.copy(),d.copy()));acts[:]=acts[-2:];obs=obs2
    if (t+1)%144==0:
        (out/'progress.json').write_text(json.dumps(dict(t=t+1,rows=t+1,elapsed_s=time.monotonic()-start)));print(plan['id'],t+1,flush=True)
 x={k:np.asarray([row[k] for row in rows]) for k in rows[0]}
 pkeys=tuple(physical_rows[0]);assert all(tuple(row)==pkeys for row in physical_rows)
 for k in pkeys:
    assert 'physical_label_'+k not in x
    v=np.asarray([row[k] for row in physical_rows]);assert v.dtype.kind!='O';x['physical_label_'+k]=v
 x.update(room_names=np.asarray(names),ahu_index=np.asarray(ahu_index),feature_names=np.asarray(ROOM_FEATURES),global_feature_names=np.asarray(GLOBAL_FEATURES),raw_observation_field_names=np.asarray([rev[i] for i in range(len(rev))]),native_action_valve_indices=np.asarray(valve_indices),native_action_water_indices=np.asarray([b.water_run,b.water_supply,b.water_pressure]))
 x['X_valid']=np.isfinite(x['X']);x['global_valid']=np.isfinite(x['global_X'])
 # Exact actual action and physical clock alignment across every predecessor row.
 assert np.array_equal(x['physical_tank_after_K'][:-1],x['physical_tank_before_K'][1:])
 assert x['actual_requested_active'].shape==(n,) and x['native_active'].shape==(n,)
 np.savez_compressed(out/'data.npz',**x)
 report=dict(scope='Supplemental generated synthetic fresh ATL CAL only, exact e119 V71 native and actual issued commands, physical labels passive from natural simulation/official meter routines. No occupancy truth, FIT or independent data accessed; one-time registered calibration. Native requests are factual policy decisions; actual solver delivered energy label is distinct.',plan=plan,steps=n,num_rooms=R,source_code_sha256=sha(Path(__file__)),notebook_sha256=sha(source),feature_source_sha256=feature_sources,physical_source_sha256=sha(HERE/'tank_physical_capture.py'),registered_panel_sha256=PANEL,registered_panel_lock=PANEL_LOCK,registered_view_sha256=VIEW,registered_view_lock=VIEW_LOCK,collection_lock_sha256=lock['lock_sha256'],data_sha256=sha(out/'data.npz'),actual_config_sha256=sha(run_cfg),all_selected_actor_response_checks=identity_checks,all_actual_prior_emitted_command_checks=history_checks,all_public_physical_tank_checks=tank_checks,all_v71_native_issued_register_checks=issued_checks,all_reward_clock_checks=n,native_idle_to_active_starts=int(np.count_nonzero(x['native_active'][1:]&~x['native_active'][:-1])),native_active_ticks=int(x['native_active'].sum()),actual_active_ticks=int(x['actual_requested_active'].sum()),storage_modified_ticks=int(x['storage_modified'].sum()),actor_replacement_ticks=rollbacks,physical_label_keys=list(pkeys),runtime_s=time.monotonic()-start)
 (out/'receipt.json').write_text(json.dumps(report,indent=2));physical_capture.restore();env.close();print(json.dumps(report),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('case_id');ap.add_argument('--cal-view',type=Path,required=True);ap.add_argument('--v71',type=Path,required=True);ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--approved-lock-sha',required=True);ap.add_argument('--out-root',type=Path,required=True);ap.add_argument('--root-approved-cal',action='store_true',required=True);a=ap.parse_args()
 assert sha(a.lock)==a.approved_lock_sha
 lock=json.loads(a.lock.read_text());lock['lock_sha256']=a.approved_lock_sha
 assert lock['view_sha256']==VIEW and lock['reference_notebook_sha256']==PARENT and tuple(lock['cal_ids'])==IDS
 for k,h in lock['sources'].items():assert sha(HERE/k)==h,k
 assert sha(a.cal_view)==VIEW and sha(a.v71)==PARENT
 manifest=json.loads(a.cal_view.read_text());assert manifest['kind']=='tank-forecast-development' and manifest['split']=='calibration' and manifest['view_lock_sha256']==VIEW_LOCK and manifest['parent_manifest_sha256']==PANEL and manifest['parent_manifest_lock']==PANEL_LOCK
 assert tuple(sorted(q['id'] for q in manifest['plans']))==IDS and all(q['split']=='calibration' and q['steps']==1728 for q in manifest['plans'])
 plan=next(q for q in manifest['plans'] if q['id']==a.case_id);assert plan['id'] in IDS
 out=a.out_root.resolve()/'episodes'/plan['id'];out.mkdir(exist_ok=True,parents=True)
 with (out/'collection.lock').open('w') as f:
    fcntl.flock(f,fcntl.LOCK_EX);assert not any((out/n).exists() for n in ('launch.json','receipt.json','data.npz','progress.json')),'No duplicate or reroll'
    while Path('/proc/meminfo').is_file():
        m=re.search(r'^MemAvailable:\s+(\d+) kB',Path('/proc/meminfo').read_text(),re.M)
        if not m or int(m.group(1))>=2000*1024:break
        print('Wait for >=2GiB free memory',flush=True);time.sleep(30)
    (out/'launch.json').write_text(json.dumps(dict(id=plan['id'],lock_sha256=a.approved_lock_sha,notebook_sha256=PARENT,collector_sha256=sha(Path(__file__)),view_sha256=VIEW),indent=2));collect(plan,manifest,a.v71.resolve(),out,lock)
