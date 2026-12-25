"""Collect causal all-room labels on the exact provisional repaired V71 reference.

Transfer FIT supplement only: exact three train-only synthetic movement scenarios.

Transfer FIT-only runner. Passive reads of existing aggregate/reward calls;
no additional occupancy sampling, no labels in actor/features, no acceptance episodes.
"""
from pathlib import Path
import hashlib,json,os,sys,math,random,time,re,argparse,fcntl
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
REPO=Path(os.environ['CO_AMAP_REPO']);DATA=REPO/'Co_Kaggle/g8/competition_material/Data'
sys.path[:0]=[str(HERE),str(DATA),str(REPO)]
from spec import ROOM_FEATURES,GLOBAL_FEATURES
from features_physical import capture_predict_inputs,finish_prediction,static_actor_mapping,features_from_actor,previous_commands
from Co_Kaggle.g8.rl.common import simulator as sim
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
PANEL_SHA='6772b058ca2dc59844d8c18bb7a055aa009556f1dbecacd9bbd1157220993a84'
PANEL_LOCK='c9449d37882841d2f520527ee0507d08e23feb5f027e2da22b8cabc6c9cfd186'
VIEWS={'train':('8288771e66264a9924023fddaf79a2c8faf1a7c23388c4952a64d482f433ae9f','7cf94fe7015541eb47892384f51d038db4e07b7812ef684a531c5b81cacd9bbc')}
CASE_IDS=('tr-transfer01','tr-transfer02','tr-transfer03')
V71_SHA='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def stamp(s):
 t=pd.Timestamp(s);return t.tz_convert('UTC') if t.tz is not None else t.tz_localize('UTC')


def collect(plan,manifest,source,out):
 n=plan['steps'];split=plan['split'];assert split=='train' and n==1152
 assert plan in manifest['plans'] and plan['id'] in CASE_IDS and plan['occupancy_kind']=='public_synthetic_transfer_agenda'
 assert sha(source)==V71_SHA
 cfg=Path(plan['config_path']);assert sha(cfg)==plan['config_sha256']
 for name,digest in plan['input_hashes'].items():assert sha(name)==digest,(name,'locked input changed')
 assert str(DATA.resolve())==str(Path(plan['data_root']).resolve())
 if plan['generator_module_dir'] is not None:sys.path.insert(0,str(plan['generator_module_dir']))
 feature_sources={k:sha(HERE/k) for k in ('spec.py','features_physical.py')}
 assert feature_sources=={'spec.py':'9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334','features_physical.py':'4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178'}
 run_cfg=out/'config.gin';run_cfg.write_bytes(cfg.read_bytes());assert sha(run_cfg)==plan['config_sha256']
 os.chdir(DATA);np.random.seed(plan['seed']);random.seed(plan['seed'])
 start=time.monotonic();env=load_hybrid_environment(run_cfg);env.metrics_path=None
 meta=create_building_meta_data(env,Path(plan['building_metadata_dir']));spec=env.action_spec();cls=sim.load_controller(71,path=source);p=cls(meta,spec);ac=p.actor;b=p.baseline
 rev={i:k for k,i in b.fields.items()};names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1) for u in b.ahus for z in u['zones']]
 R=len(names);assert R==plan['num_rooms'] and len(b.ahus)==plan['num_ahus'] and len(set(names))==R
 area,ahu_index=static_actor_mapping(ac,b)
 def vector(v):return np.asarray(v,dtype=float).copy() if v is not None else np.full(R,np.nan)
 building=env.building;occ=building.occupancy;assert building.simulator._occupancy is occ
 # Record only naturally invoked getter calls, not private occupancy cache.
 owner=next(k for k in type(building).mro() if isinstance(k.__dict__.get('num_occupants'),property));getter=owner.__dict__['num_occupants']
 raw_occ=occ.average_zone_occupancy;saved={};capture=None
 def occupancy_spy(zone_id,start_time,end_time):
  value=raw_occ(zone_id,start_time,end_time)
  if capture is not None:
   assert zone_id not in capture,'Duplicate zone within aggregate getter'
   capture[zone_id]=(float(value),stamp(start_time),stamp(end_time))
  return value
 occ.average_zone_occupancy=occupancy_spy
 def count_hook(self):
  nonlocal capture
  assert capture is None;capture={}
  try:
   public=getter.fget(self);snap=capture
  finally:capture=None
  now=stamp(self.current_timestamp)
  assert set(snap)==set(names),'Aggregate getter zone mapping mismatch'
  assert all(t0==now-pd.Timedelta(minutes=5) and t1==now for _,t0,t1 in snap.values()),'Wrong label interval'
  saved.update(public_count=int(public),labels={k:v[0] for k,v in snap.items()},interval=(now-pd.Timedelta(minutes=5),now),public_clock=now)
  assert int(sum(saved['labels'].values()))==saved['public_count']
  return public
 owner.num_occupants=property(count_hook,getter.fset,getter.fdel,getter.__doc__)
 native_reward=env.get_reward_info_and_response;rbuf=[]
 def reward(*a,**k):
  rr=native_reward(*a,**k);rbuf.append(rr);return rr
 env.get_reward_info_and_response=reward
 # Snapshot response before native predict moves pending( t-1 ) to observed.
 resp_cls=cls.__init__.__globals__['AdaptiveMaterialZoneResponse'];prev_predict=resp_cls.predict;pr={}
 def pred_hook(self,temperature,*,outdoor=None,skip_adapt=False):
  pr.clear();pr.update(capture_predict_inputs(self,skip_adapt));pr['_response']=self;result=prev_predict(self,temperature,outdoor=outdoor,skip_adapt=skip_adapt);finish_prediction(pr,result,R);return result
 resp_cls.predict=pred_hook
 tp_owner=next(k for k in type(ac).mro() if 'targets' in k.__dict__ and getattr(k,'targets') is not None);native_targets=tp_owner.__dict__['targets']
 feats={};acts=[];target_actor_calls=[];previous_count=np.nan;obs=None
 def targets(self,baseline,now,soon,people):
  # Native proposal and derived count-cap are NOT target model predictors. G's
  # legacy cap column is retained only for source schema provenance; V72 model
  # transformation MUST exclude it, native masks/counts/conf are scoring baselines only.
  assert pr.get('_response') is self.response,'Feature snapshot must belong to selected native response'
  X,G=features_from_actor(self,baseline,obs,now,soon,people,pr,previous_count,acts,(area,ahu_index))
  target_actor_calls.append(self)
  assert float(G[6])==np.float32(baseline._value(obs,baseline.fields.get('hws_supply_water_temperature_sensor'))),'Physical measured tank mismatch'
  low,high=native_targets(self,baseline,now,soon,people);dep=self.departures
  dep_vac=np.zeros(R,dtype=bool);dep_count=np.zeros(R,dtype=float);conf=np.full(R,np.nan)
  if dep is not None:dep_count=vector(dep.counts);conf=vector(dep.confidence_err)
  if self.ctx_now and not self.ctx_empty and not self.ctx_eod_off:dep_vac=(np.asarray(low)<b.comfort[0]-.5)&(np.asarray(high)>b.comfort[1]+.5)
  feats.update(_actor=self,_response=self.response,virtual_tank=float(self.ctx_tank),X=X,G=G,native_vacant=dep_vac,native_counts=dep_count,native_conf=conf,low=vector(low),high=vector(high),native_gate=bool(dep is not None),native_ctx_now=bool(self.ctx_now),native_ctx_empty=bool(self.ctx_empty),native_ctx_eod=bool(self.ctx_eod_off));return low,high
 tp_owner.targets=targets
 obs,_=env.reset();rbuf.clear();sim_start=stamp(plan['start']);assert stamp(building.current_timestamp)==sim_start
 norm=float(env.occupancy_normalization_constant);assert norm==0.,'Training contract requires actual unscaled aggregate'
 arrays={k:[] for k in ('X','global_X','count_now','count_action','native_vacant','native_counts','native_confidence','native_low','native_high','decision_time','label_start','label_end','action_label_start','action_label_end','action_sha','raw_schedule','native_gate','native_ctx_now','native_ctx_empty','native_ctx_eod','selected_virtual_tank_K','selected_native_target_calls','selected_actor_replaced','v71_storage_modified','v71_storage_reference_K','v71_storage_issued_K','v71_storage_active_compensation')}
 count_err=0.;aggregate_reconciliation=0;lag_checked=0;local_clock_checked=0;final_actor_checks=0;physical_tank_checks=0;issued_history_checks=0;storage_issued_checks=0
 for t in range(n):
  expected=sim_start+pd.Timedelta(minutes=5*t);clock=stamp(building.current_timestamp);actual_clock=pd.Timestamp(building.current_timestamp)
  assert clock==expected==saved['public_clock']
  prior=dict(saved);raw_now=b._value(obs,b.fields.get('comfort_mode_now'));raw_soon=b._value(obs,b.fields.get('comfort_mode_soon'))
  assert math.isfinite(raw_now) and math.isfinite(raw_soon) and raw_now in (0.,1.) and raw_soon in (0.,1.)
  feats.clear();pr.clear();target_actor_calls.clear();old_actor=p.actor
  a=sim.validate_action(p.get_action(obs),spec);assert feats and pr
  live=p.actor
  assert feats['_actor'] is live and feats['_response'] is live.response and target_actor_calls[-1] is live,'Discarded speculative branch cannot be the final feature row'
  final_actor_checks+=1
  physical=b._value(obs,b.fields.get('hws_supply_water_temperature_sensor'));assert np.isfinite(physical) and float(feats['G'][6])==np.float32(physical)
  physical_tank_checks+=1
  for lag,offset in ((1,25),(2,34)):
   expected_history=np.stack(previous_commands(b,acts,lag),axis=-1).astype('float32')
   assert np.array_equal(feats['X'][:,offset:offset+9],expected_history,equal_nan=True),'Causal prior command history differs from actual emitted action'
   issued_history_checks+=1
  storage=getattr(p.storage_safety,'previous',None);modified=bool(storage and storage['modified']);reference=float(storage['reference']) if storage else np.nan;issued=float(storage['issued']) if storage else np.nan
  active_compensation=False
  if storage is not None:
   assert abs(float(storage['actual'])-float(physical))<1.e-4,'V71 stored physical sensor differs'
   assert abs(issued-(310.+40.*(.5+.5*float(a['continuous_action'][b.water_supply]))))<1.e-4,'V71 recorded issued command differs'
   storage_issued_checks+=1
   active_compensation=bool(modified and float(storage['gap'])>0. and a['discrete_action'][b.water_run] and any(float(a['continuous_action'][z['valve']])>-1. for u in b.ahus for z in u['zones']))
  X,G=feats['X'],feats['G'];assert X.shape==(R,len(ROOM_FEATURES)) and G.shape==(len(GLOBAL_FEATURES),)
  goal=actual_clock.hour+actual_clock.minute/60.;g_hour=float(G[4]);assert min(abs(g_hour-goal),abs(g_hour-goal+24),abs(g_hour-goal-24))<1.e-3 and int(G[5])==actual_clock.weekday()
  local_clock_checked+=1
  # Use actual labels only AFTER action was chosen; never pass to actor/features.
  y=np.asarray([prior['labels'][r] for r in names],dtype=float);assert np.all(np.isfinite(y)) and np.all(y>=0) and np.all(y==np.rint(y))
  assert prior['public_count']==int(y.sum());decoded=G[-1]*(norm+1)+norm;count_err=max(count_err,abs(decoded-int(y.sum())));assert abs(decoded-y.sum())<1.e-4
  aggregate_reconciliation+=1
  a_sha=hashlib.sha256(a['continuous_action'].tobytes()+a['discrete_action'].tobytes()).hexdigest()
  obs2,rw,terminated,truncated,_=env.step(a);assert not terminated and not truncated and len(rbuf)==1
  info,rs=rbuf.pop();action_truth=np.asarray([info.zone_reward_infos[r].average_occupancy for r in names],dtype=float);assert set(info.zone_reward_infos)==set(names)
  assert np.all(np.isfinite(action_truth)) and np.all(action_truth>=0) and np.all(action_truth==np.rint(action_truth))
  action_start=stamp(info.start_timestamp.ToJsonString());action_end=stamp(info.end_timestamp.ToJsonString());assert action_start==clock+pd.Timedelta(minutes=5) and action_end==clock+pd.Timedelta(minutes=10),'Reward interval mismatch'
  if t>=2:assert np.array_equal(arrays['count_action'][-2],y);lag_checked+=1
  vals=dict(X=X,global_X=G,count_now=y,count_action=action_truth,native_vacant=feats['native_vacant'],native_counts=feats['native_counts'],native_confidence=feats['native_conf'],native_low=feats['low'],native_high=feats['high'],decision_time=actual_clock.isoformat(),label_start=prior['interval'][0].isoformat(),label_end=prior['interval'][1].isoformat(),action_label_start=info.start_timestamp.ToJsonString(),action_label_end=info.end_timestamp.ToJsonString(),action_sha=a_sha,raw_schedule=np.asarray([raw_now,raw_soon],dtype=np.float32),selected_virtual_tank_K=feats['virtual_tank'],selected_native_target_calls=len(target_actor_calls),selected_actor_replaced=bool(live is not old_actor),v71_storage_modified=modified,v71_storage_reference_K=reference,v71_storage_issued_K=issued,v71_storage_active_compensation=active_compensation,**{k:feats[k] for k in ('native_gate','native_ctx_now','native_ctx_empty','native_ctx_eod')})
  for k,v in vals.items():arrays[k].append(v)
  previous_count=G[0];acts.append((a['continuous_action'].copy(),a['discrete_action'].copy()));acts[:]=acts[-2:];obs=obs2
  if (t+1)%144==0:out.joinpath('progress.json').write_text(json.dumps(dict(t=t+1,rows=(t+1)*R,elapsed_s=time.monotonic()-start)));print(plan['id'],t+1,flush=True)
 x={k:np.asarray(v) for k,v in arrays.items()};x.update(room_names=np.asarray(names),ahu_index=ahu_index,feature_names=np.asarray(ROOM_FEATURES),global_feature_names=np.asarray(GLOBAL_FEATURES));x['X_valid']=np.isfinite(x['X']);x['global_valid']=np.isfinite(x['global_X']);x['raw_schedule_now']=x['raw_schedule'][:,0].astype(bool);x['raw_schedule_soon']=x['raw_schedule'][:,1].astype(bool)
 np.savez_compressed(out/'data.npz',**x)
 receipt=dict(plan=plan,steps=n,num_rooms=R,num_room_ticks=n*R,shape=x['X'].shape,notebook_sha256=sha(source),source_code_sha256=sha(Path(__file__)),feature_source_sha256=feature_sources,actual_config_sha256=sha(run_cfg),data_sha256=sha(out/'data.npz'),registered_panel_sha256=PANEL_SHA,registered_panel_lock=PANEL_LOCK,registered_view_sha256=VIEWS[split][0],registered_view_lock=VIEWS[split][1],all_decision_count_reconciliations=aggregate_reconciliation,all_reward_t_minus2_checks=lag_checked,all_public_clock_checks=local_clock_checked,all_selected_actor_response_checks=final_actor_checks,all_physical_tank_sensor_checks=physical_tank_checks,all_actual_prior_emitted_command_checks=issued_history_checks,v71_storage_issued_command_checks=storage_issued_checks,v71_selected_virtual_tank_steps=int(np.count_nonzero(np.abs(x['selected_virtual_tank_K']-x['global_X'][:,6])>1.e-4)),v71_actor_replacement_steps=int(np.count_nonzero(x['selected_actor_replaced'])),v71_multiple_target_call_steps=int(np.count_nonzero(x['selected_native_target_calls']>1)),v71_modified_steps=int(np.count_nonzero(x['v71_storage_modified'])),v71_active_compensation_steps=int(np.count_nonzero(x['v71_storage_active_compensation'])),headcount_normalizer=norm,max_headcount_integer_reconciliation_error=count_err,total_runtime_s=time.monotonic()-start,count_range=[float(x['count_now'].min()),float(x['count_now'].max())],count_transitions=int(np.count_nonzero(np.diff(x['count_now'],axis=0))),raw_schedule_present=True,scope='TRANSFER FIT ONLY, actual provisional repaired V71 factual reference (not an independent acceptance claim); all-room current/action occupancy labels. No native vacancy/cap as learned inputs, no acceptance accessed. Passive existing calls, exact action history and label timing.')
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2));env.close();print(json.dumps(receipt),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('case_id');ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--approved-panel-sha',required=True,help='Exact transfer FIT-only fold-view SHA');ap.add_argument('--v71',type=Path,required=True);ap.add_argument('--approved-collector-sha',required=True);ap.add_argument('--out-root',type=Path,required=True);ap.add_argument('--root-approved-transfer-fit',action='store_true',required=True);args=ap.parse_args()
 assert sha(args.panel)==args.approved_panel_sha and args.approved_panel_sha in {v[0] for v in VIEWS.values()} and sha(Path(__file__))==args.approved_collector_sha and sha(args.v71)==V71_SHA
 manifest=json.loads(args.panel.read_text());assert manifest['parent_manifest_lock']==PANEL_LOCK and manifest['parent_manifest_sha256']==PANEL_SHA
 split=manifest['split'];assert split in VIEWS and VIEWS[split]==(args.approved_panel_sha,manifest['view_lock_sha256'])
 assert manifest['kind']=='occupancy-transfer-supplement' and all(p['split']=='train' for p in manifest['plans']) and tuple(sorted(p['id'] for p in manifest['plans']))==CASE_IDS
 plan=next(p for p in manifest['plans'] if p['id']==args.case_id);assert plan['split']=='train' and plan['id'] in CASE_IDS,'Only registered transfer FIT cases'
 out=args.out_root.resolve()/'episodes'/plan['id'];out.mkdir(exist_ok=True,parents=True)
 with (out/'collection.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);assert not any((out/n).exists() for n in ('launch.json','receipt.json','data.npz','progress.json')),'No duplicate or reroll'
  while Path('/proc/meminfo').is_file():
   m=re.search(r'^MemAvailable:\s+(\d+) kB',Path('/proc/meminfo').read_text(),re.M)
   if not m or int(m.group(1))>=1800*1024:break
   print('Wait for >1.8GiB free memory',flush=True);time.sleep(30)
  (out/'launch.json').write_text(json.dumps(dict(case_id=plan['id'],panel_sha256=PANEL_SHA,panel_lock=PANEL_LOCK,view_sha256=args.approved_panel_sha,view_lock=manifest['view_lock_sha256'],collector_sha256=sha(Path(__file__)),v71_sha256=V71_SHA),indent=2));collect(plan,manifest,args.v71.resolve(),out)
