"""Generate supervised occupancy labels from real simulator rollouts, independent of causal features."""
import json,hashlib,sys,random,time,re,os,math
from pathlib import Path
from collections import Counter
import numpy as np
W=Path(__file__).resolve().parent
O=W.parent
sys.path.insert(0,str(O))
from spec import ROOM_FEATURES,GLOBAL_FEATURES
from features import capture_predict_inputs,finish_prediction,static_actor_mapping,features_from_actor
REPO=Path(os.environ['CO_AMAP_REPO']).expanduser().resolve()
DATA=REPO/'Co_Kaggle/g8/competition_material/Data'
MANIFEST_SHA='f0ac1316a454d5d0b7aa9f5b36f33aa9b7a932bff05dbf2894f347e5bdf07a95'
sys.path[:0]=[str(REPO),str(DATA)]
from Co_Kaggle.g8.rl.common import simulator as sim
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
SOURCE=REPO/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
NATIVE_SHA='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
# Snapshot source at process import; never claim an end-of-run on-disk hash is the executed source.
EXECUTED_SOURCE_SHA=sha(Path(__file__))
FEATURE_SOURCES={k:sha(O/k) for k in ('spec.py','features.py')}
def collect(plan,steps=None,outdir=None):
 n=plan['steps'];assert n==864 and steps is None and plan['split']=='holdout2'
 assert plan['stock_config_exact'] and plan['config_overrides']==[]
 assert plan['occupancy_seed']==17321 and plan['convection_seed']==5 and plan['global_seed']==701613
 out=Path(outdir).resolve();assert out==O/'sealed_holdout2'/plan['id'];out.mkdir(exist_ok=True,parents=True,mode=0o700)
 assert sha(SOURCE)==NATIVE_SHA
 cfg=DATA/'smart_buildings/training_scenarios'/plan['scenario']/'config.gin'
 manifest=json.loads((W/'manifest.json').read_text());assert sha(W/'manifest.json')==MANIFEST_SHA
 assert plan in manifest['plans'] and plan['scenario'] not in manifest['forbidden_pairs']
 for name,h in plan['source_files_sha256'].items():assert sha(cfg.parent/name)==h,(name,'stock source changed')
 raw=cfg.read_bytes();src=raw.decode()
 assert re.search(r"(?m)^start_timestamp = '([^']+)'",src).group(1)==plan['start']
 assert int(re.search(r'(?m)^StochasticConvectionSimulator.seed = (\d+)',src).group(1))==plan['convection_seed']
 assert not re.search(r'(?m)^\s*(randomized_occupancy/RandomizedArrivalDepartureOccupancy\.seed|seed)\s*=',src)
 occ_src=DATA/'smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py'
 assert sha(occ_src)==manifest['stock_seed_basis']['occupancy_seed_source_sha256']
 assert re.search(r'seed: int \| None = 17321',occ_src.read_text())
 run_cfg=out/'config.gin';run_cfg.write_bytes(raw);assert sha(run_cfg)==sha(cfg)
 os.chdir(DATA);np.random.seed(plan['global_seed']);random.seed(plan['global_seed'])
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
 norm=float(env.occupancy_normalization_constant);count_err=0.
 time_value=lambda x:np.datetime64(str(x).replace('Z','').replace(' ','T'),'s')
 dt=np.timedelta64(5,'m')
 for t in range(n):
  # Label now extracted from exact cache accompanying this observation, retained only for offline write.
  cache_now=dict(saved.get('label_cache',{}));label_window=saved.get('label_interval');assert label_window is not None
  clock=env.building.current_timestamp.isoformat()
  assert str(env.building.current_timestamp)==saved['public_clock']
  assert time_value(label_window[0])==time_value(clock)-dt and time_value(label_window[1])==time_value(clock)
  y=np.asarray([cache_now[r] for r in names],dtype=float);assert np.all(np.isfinite(y)) and np.all(y>=0)
  feats.clear();pr.clear();a=sim.validate_action(p.get_action(obs),spec)
  assert feats and pr and 'G' in feats
  X,G=feats['X'],feats['G'];assert abs(saved['public_count']-int(y.sum()))==0,'gateway headcount alignment failed (seal remains closed)'
  decoded=G[-1]*(norm+1)+norm;count_err=max(count_err,abs(decoded-int(y.sum())));assert abs(decoded-int(y.sum()))<1e-4
  a_sha=hashlib.sha256(a['continuous_action'].tobytes()+a['discrete_action'].tobytes()).hexdigest()
  obs2,rw,terminated,truncated,_=env.step(a);assert not terminated and not truncated and len(rbuf)==1
  info,rs=rbuf.pop();action_truth=np.asarray([info.zone_reward_infos[r].average_occupancy for r in names],dtype=float)
  assert set(info.zone_reward_infos)==set(names),('zone map mismatch',set(info.zone_reward_infos)-set(names),set(names)-set(info.zone_reward_infos))
  assert time_value(info.start_timestamp.ToJsonString())==time_value(clock)+dt
  assert time_value(info.end_timestamp.ToJsonString())==time_value(clock)+2*dt
  if t>=2:assert np.array_equal(arrays['count_action'][-2],y),'timestamp-aligned label replay mismatch'
  vals=dict(X=X,global_X=G,count_now=y,count_action=action_truth,native_vacant=feats['native_vacant'],native_counts=feats['native_counts'],native_confidence=feats['native_conf'],native_low=feats['low'],native_high=feats['high'],
    decision_time=clock,label_start=label_window[0],label_end=label_window[1],action_label_start=info.start_timestamp.ToJsonString(),action_label_end=info.end_timestamp.ToJsonString(),action_sha=a_sha)
  for k,v in vals.items():arrays[k].append(v)
  previous_count=G[0];acts.append((a['continuous_action'].copy(),a['discrete_action'].copy()));acts[:]=acts[-2:];obs=obs2
  if (t+1)%144==0 or t+1==n:
   out.joinpath('progress.json').write_text(json.dumps(dict(t=t+1,elapsed=time.monotonic()-tstart)))
   print(plan['id'],t+1,flush=True)
 x={k:np.asarray(v) for k,v in arrays.items()};x.update(room_names=np.asarray(names),ahu_index=ahu_index,feature_names=np.asarray(ROOM_FEATURES),global_feature_names=np.asarray(GLOBAL_FEATURES))
 # Preserve absent data explicitly, never fill with labels/next readings; model may fit its imputer on train only.
 x['X_valid']=np.isfinite(x['X']);x['global_valid']=np.isfinite(x['global_X'])
 np.savez_compressed(out/'data.npz',**x)
 # Opaque sealed data only. Do not compute/print occupancy distribution, event coverage or scores.
 assert len(x['decision_time'])==864 and time_value(x['decision_time'][0])==time_value(plan['start'])
 assert time_value(x['decision_time'][-1])+dt==time_value(plan['end_exclusive_local_sim_clock'])
 info=dict(plan=plan,steps=n,notebook_sha256=sha(SOURCE),source_code_sha256=EXECUTED_SOURCE_SHA,feature_source_sha256=FEATURE_SOURCES,actual_config_sha256=sha(run_cfg),data_sha256=sha(out/'data.npz'),registered_manifest_sha256=MANIFEST_SHA,
   stock_config_byte_exact=True,config_overrides=[],label_alignment_assertions_passed=True,gateway_headcount_alignment_assertions_passed=True,causal_feature_contract_unchanged=True,
   no_label_statistics_or_controller_outcomes_computed=True,runtime_s=time.monotonic()-tstart)
 out.joinpath('receipt.json').write_text(json.dumps(info,indent=2));env.close()
 (out/'data.npz').chmod(0o600)
 print(json.dumps(info),flush=True)
if __name__=='__main__':
 import argparse,fcntl
 parser=argparse.ArgumentParser(description='Collect an approved exact-stock sealed occupancy episode; never inspect label outcomes.')
 parser.add_argument('case_id');parser.add_argument('--approved-manifest-sha',required=True)
 a=parser.parse_args();assert a.approved_manifest_sha==MANIFEST_SHA==sha(W/'manifest.json')
 plan=next(p for p in json.load(open(W/'manifest.json'))['plans'] if p['id']==a.case_id)
 out=O/'sealed_holdout2'/plan['id'];out.mkdir(exist_ok=True,parents=True,mode=0o700)
 with (out/'collection.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  # No automatic reroll or resume after failed/partially collected outputs.
  assert not (out/'launch.json').exists() and not (out/'receipt.json').exists() and not (out/'data.npz').exists() and not (out/'progress.json').exists(), 'Do not rerun or replace any test trajectory'
  m=Path('/proc/meminfo')
  while m.is_file():
   r=re.search(r'^MemAvailable:\s+(\d+) kB',m.read_text(),re.M)
   if not r or int(r.group(1))>=1800*1024:break
   print('waiting for >1.8 GiB available memory before loading stock env',flush=True);time.sleep(30)
  (out/'launch.json').write_text(json.dumps(dict(plan_id=plan['id'],manifest_sha256=MANIFEST_SHA,adapter_sha256=EXECUTED_SOURCE_SHA,feature_source_sha256=FEATURE_SOURCES,launch_status='one approved exact-stock sealed generation'),indent=2))
  collect(plan,None,out)
