"""Generate supervised occupancy labels from real simulator rollouts, independent of causal features."""
import json,hashlib,sys,random,time,re,os,math
from pathlib import Path
from collections import Counter
import numpy as np
from spec import ROOM_FEATURES,GLOBAL_FEATURES
from features import capture_predict_inputs,finish_prediction,static_actor_mapping,features_from_actor
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
REPO=Path(os.environ.get('CO_AMAP_REPO','')).expanduser().resolve()
if not (REPO/'Co_Kaggle/g8/competition_material/Data').is_dir():
    raise RuntimeError('Set CO_AMAP_REPO to the Co_AMAP repository checkout')
DATA=REPO/'Co_Kaggle/g8/competition_material/Data'
sys.path[:0]=[str(REPO),str(DATA)]
from Co_Kaggle.g8.rl.common import simulator as sim
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
SOURCE=REPO/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
NATIVE_SHA='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
# Snapshot source at process import; never claim an end-of-run on-disk hash is the executed source.
EXECUTED_SOURCE_SHA=sha(Path(__file__))
FEATURE_SOURCES={k:sha(HERE/k) for k in ('spec.py','features.py')}
def collect(plan,steps=None,outdir=None):
 n=steps or plan['steps'];out=Path(outdir) if outdir is not None else W/'episodes'/plan['id'];out.mkdir(exist_ok=True,parents=True)
 assert sha(SOURCE)==NATIVE_SHA
 cfg=DATA/'smart_buildings/training_scenarios'/plan['scenario']/'config.gin'
 assert sha(cfg)==plan['base_config_sha256']
 seed=plan['seed'];src=cfg.read_text()
 src,m=re.subn(r"(?m)^start_timestamp = '[^']+'",f"start_timestamp = '{plan['start']}'",src);assert m==1
 src,m=re.subn(r'(?m)^StochasticConvectionSimulator.seed = [0-9]+$',f'StochasticConvectionSimulator.seed = {seed+1}',src);assert m==1
 if 'occupancy_assignment_override' in plan:
  assert plan['split']=='train' and plan.get('provenance')=='train_only_synthetic_occupancy_assignment_real_simulator'
  src,m=re.subn(r'(?m)^work_occupancy = [0-9]+$',f"work_occupancy = {int(plan['occupancy_assignment_override'])}",src);assert m==1
 src+=f'\nrandomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {seed}\n'
 run_cfg=out/'config.gin';run_cfg.write_text(src)
 os.chdir(DATA);np.random.seed(seed);random.seed(seed)
 tstart=time.monotonic();env=load_hybrid_environment(run_cfg);env.metrics_path=None
 # Do not set private normalization constants or alter physics.
 meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec();cls=sim.load_controller(68,path=SOURCE);p=cls(meta,spec);ac=p.actor
 b=p.baseline;rev={i:k for k,i in b.fields.items()}
 names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1) for u in b.ahus for z in u['zones']]
 R=len(names);assert R==len(set(names)) and R>0
 # Metadata-only mapping; no private room graph/order to the model.
 area,ahu_index=static_actor_mapping(ac,b)
 def vector(v):return np.asarray(v,dtype=float).copy() if v is not None else np.full(R,np.nan)
 def attr(x,k):return vector(getattr(x,k,None))
 def finite(v):return float(v) if v is not None and math.isfinite(float(v)) else np.nan
 saved={}
 # Snapshot the naturally invoked aggregate-headcount getter and the known cache *after* original returns.
 # No additional occupancy query, reset, or sampling; no truth is available in feature collection closures.
 building=env.building;occ=building.occupancy
 owner=next(k for k in type(building).mro() if isinstance(k.__dict__.get('num_occupants'),property))
 getter=owner.__dict__['num_occupants']
 def count_hook(self):
  p0=getter.fget(self)
  key=occ._occupancy_cache_key
  saved['public_count']=int(p0);saved['label_cache']={r:float(v) for r,v in occ._occupancy_cache.items()};saved['label_interval']=tuple(str(k) for k in key);saved['public_clock']=str(self.current_timestamp)
  return p0
 owner.num_occupants=property(count_hook,getter.fset,getter.fdel,getter.__doc__)
 native_reward=env.get_reward_info_and_response
 rbuf=[]
 def reward(*a,**k):
  v=native_reward(*a,**k);rbuf.append(v);return v
 env.get_reward_info_and_response=reward
 # Prediction hook captures the *already committed* commands. response.predict replaces observed with pending;
 # snapshot beforehand or the command/response alignment is off by one full sensor sample.
 resp_cls=cls.__init__.__globals__['AdaptiveMaterialZoneResponse']
 prev_predict=resp_cls.predict;pr={}
 def pred_hook(self,temperature,*,outdoor=None,skip_adapt=False):
  pr.update(capture_predict_inputs(self,skip_adapt))
  result=prev_predict(self,temperature,outdoor=outdoor,skip_adapt=skip_adapt)
  finish_prediction(pr,result,R);return result
 resp_cls.predict=pred_hook
 # At the target-selection boundary, after model updates, before executing the action for this tick.
 tp_owner=next(k for k in type(ac).mro() if 'targets' in k.__dict__ and getattr(k,'targets') is not None);native_targets=tp_owner.__dict__['targets']
 feats={};acts=[];previous_count=np.nan;obs=None
 def targets(self,baseline,now,soon,people):
  X,G=features_from_actor(self,b,obs,now,soon,people,pr,previous_count,acts,(area,ahu_index))
  lo,hi=native_targets(self,baseline,now,soon,people)
  dep=self.departures
  dep_vac=np.zeros(R,dtype=bool);dep_count=np.zeros(R,dtype=float);conf=np.full(R,np.nan)
  if dep is not None:dep_count=vector(dep.counts);conf=vector(dep.confidence_err)
  if self.ctx_now and not self.ctx_empty and not self.ctx_eod_off:
   dep_vac=(np.asarray(lo)<b.comfort[0]-.5)&(np.asarray(hi)>b.comfort[1]+.5)
  feats.update(X=X,G=G,native_vacant=dep_vac,native_counts=dep_count,native_conf=conf,low=vector(lo),high=vector(hi))
  return lo,hi
 tp_owner.targets=targets
 obs,_=env.reset();rbuf.clear();assert env.building.current_timestamp.strftime('%Y-%m-%d %H:%M')==plan['start']
 arrays={k:[] for k in ('X','global_X','count_now','count_action','native_vacant','native_counts','native_confidence','native_low','native_high','decision_time','label_start','label_end','action_label_start','action_label_end','action_sha')}
 norm=float(env.occupancy_normalization_constant);count_err=0.;shift_checks=[]
 for t in range(n):
  # Label now extracted from exact cache accompanying this observation, retained only for offline write.
  cache_now=dict(saved.get('label_cache',{}));label_window=saved.get('label_interval');assert label_window is not None
  clock=env.building.current_timestamp.isoformat()
  assert str(env.building.current_timestamp)==saved['public_clock']
  y=np.asarray([cache_now[r] for r in names],dtype=float);assert np.all(np.isfinite(y)) and np.all(y>=0)
  feats.clear();pr.clear();a=sim.validate_action(p.get_action(obs),spec)
  assert feats and pr and 'G' in feats
  X,G=feats['X'],feats['G'];assert abs(saved['public_count']-int(y.sum()))==0,(t,saved['public_count'],y.sum())
  decoded=G[-1]*(norm+1)+norm;count_err=max(count_err,abs(decoded-int(y.sum())));assert abs(decoded-int(y.sum()))<1e-4
  a_sha=hashlib.sha256(a['continuous_action'].tobytes()+a['discrete_action'].tobytes()).hexdigest()
  obs2,rw,terminated,truncated,_=env.step(a);assert not terminated and not truncated and len(rbuf)==1
  info,rs=rbuf.pop();action_truth=np.asarray([info.zone_reward_infos[r].average_occupancy for r in names],dtype=float)
  assert set(info.zone_reward_infos)==set(names),('zone map mismatch',set(info.zone_reward_infos)-set(names),set(names)-set(info.zone_reward_infos))
  if t:shift_checks.append(np.array_equal(arrays['count_action'][-1],y))
  vals=dict(X=X,global_X=G,count_now=y,count_action=action_truth,native_vacant=feats['native_vacant'],native_counts=feats['native_counts'],native_confidence=feats['native_conf'],native_low=feats['low'],native_high=feats['high'],
    decision_time=clock,label_start=label_window[0],label_end=label_window[1],action_label_start=info.start_timestamp.ToJsonString(),action_label_end=info.end_timestamp.ToJsonString(),action_sha=a_sha)
  for k,v in vals.items():arrays[k].append(v)
  previous_count=G[0];acts.append((a['continuous_action'].copy(),a['discrete_action'].copy()));acts[:]=acts[-2:];obs=obs2
  if (t+1)%144==0 or t+1==n:
   out.joinpath('progress.json').write_text(json.dumps(dict(t=t+1,rows=(t+1)*R,elapsed=time.monotonic()-tstart)))
   print(plan['id'],t+1,flush=True)
 x={k:np.asarray(v) for k,v in arrays.items()};x.update(room_names=np.asarray(names),ahu_index=ahu_index,feature_names=np.asarray(ROOM_FEATURES),global_feature_names=np.asarray(GLOBAL_FEATURES))
 # Preserve absent data explicitly, never fill with labels/next readings; model may fit its imputer on train only.
 x['X_valid']=np.isfinite(x['X']);x['global_valid']=np.isfinite(x['global_X'])
 np.savez_compressed(out/'data.npz',**x)
 info=dict(plan=plan,steps=n,num_rooms=R,num_room_ticks=n*R,shape=x['X'].shape,notebook_sha256=sha(SOURCE),source_code_sha256=EXECUTED_SOURCE_SHA,feature_source_sha256=FEATURE_SOURCES,actual_config_sha256=sha(run_cfg),data_sha256=sha(out/'data.npz'),
   headcount_normalizer=norm,max_headcount_integer_reconciliation_error=count_err,prior_action_label_matches_current_fraction=float(np.mean(shift_checks)) if shift_checks else None,
   unique_room_counts=np.unique(x['count_now']).tolist(),positive_roomtick_fraction=float((x['count_now']>0).mean()),count_range=[float(x['count_now'].min()),float(x['count_now'].max())],
   num_missing_X=int((~x['X_valid']).sum()),num_missing_G=int((~x['global_valid']).sum()),runtime_s=time.monotonic()-tstart,
   note='Causal feature hook receives no private occupancy cache, reward, post-action meter, or simulator thermal state. Ground truth sampled only from the naturally computed observation-headcount cache / real reward. No additional occupancy calls.')
 out.joinpath('receipt.json').write_text(json.dumps(info,indent=2));env.close()
 print(json.dumps(info),flush=True)
if __name__=='__main__':
 man=HERE/('manifest_augmentation.json' if sys.argv[1].startswith('augmentation-') else 'manifest_seasonal.json' if sys.argv[1].startswith('seasonal-') else 'manifest.json')
 plan=next(p for p in json.load(open(man))['plans'] if p['id']==sys.argv[1])
 import fcntl
 n=int(sys.argv[2]) if len(sys.argv)>2 else None
 out=Path(sys.argv[3]).resolve() if len(sys.argv)>3 else W/('sealed_holdout' if plan['split']=='holdout' else 'episodes')/plan['id'];out.mkdir(exist_ok=True,parents=True)
 with (out/'collection.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  prior=out/'receipt.json'
  if prior.is_file():
   d=json.load(prior.open())
   assert d['plan']==plan and d['steps']==(n or plan['steps']) and sha(out/'data.npz')==d['data_sha256']
   print('already verified; skip',plan['id'],flush=True)
  else:
   if plan.get('provenance')=='extra_public_weather_window_real_simulator':
    # Do not launch another memory-heavy environment while a learner occupies the shared VM.
    # This is runner scheduling only: no feature, seed, config or policy changes.
    mem=Path('/proc/meminfo')
    while mem.is_file():
     m=re.search(r'^MemAvailable:\s+(\d+) kB',mem.read_text(),re.M)
     if not m or int(m.group(1))>=1100*1024:break
     print('waiting for >1.1 GiB available memory before launching',plan['id'],flush=True)
     time.sleep(20)
   collect(plan,n,out)
