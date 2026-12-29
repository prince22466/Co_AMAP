"""Public-input artifact replay, not closed-loop performance validation."""
import argparse,copy,json,os,sys,time,random,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--v78',type=Path,required=True);p.add_argument('--v79',type=Path,required=True);p.add_argument('--steps',type=int,default=950);p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
a.repo=a.repo.resolve();a.trace=a.trace.resolve();a.v78=a.v78.resolve();a.v79=a.v79.resolve();a.out=a.out.resolve()
data=a.repo/'Co_Kaggle/g8/competition_material/Data'
os.chdir(data);sys.path[:0]=[str(data),str(a.repo)]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin'
random.seed(184271);np.random.seed(184271);env=load_hybrid_environment(cfg);env.metrics_path=None
try:meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
finally:env.close()
rows=[]
for i,line in enumerate(a.trace.open()):
 if i>=a.steps:break
 r=json.loads(line);assert r['step']==i;rows.append((np.asarray(r['request']['readings_normalized'],np.float32),r['gateway_action']))
def controller(path,version,enabled=None):
 cls=load_controller(version,path=path)
 if enabled is not None:cls.get_action.__globals__['V79_FEEDBACK_ENABLED']=enabled
 return cls(copy.deepcopy(meta),spec)
base=controller(a.v78,78);off=controller(a.v79,79,False);on=controller(a.v79,79,True)
def gateway(policy,obs):
 r=validate_action(policy.get_action(obs.copy()),spec)
 return {k:v.tolist() for k,v in r.items()}
first=None;changes=0;feedback_rows=0;time_off=time_on=0.;last_f=None
for i,(obs,expected) in enumerate(rows):
 u=gateway(base,obs)
 assert u==expected,('V78 input parity',i)
 t=time.perf_counter();v=gateway(off,obs);time_off+=time.perf_counter()-t
 assert v==u,('V79 disabled parity',i)
 t=time.perf_counter();w=gateway(on,obs);time_on+=time.perf_counter()-t
 if w!=u:
  changes+=1
  if first is None:first=i
 f=getattr(on.actor,'_v79_feedback',None)
 if f is not None:
  feedback_rows+=int(f.observed>0)
  last_f={'observed_room_horizons':int(f.observed),'qualified_room_counts':np.sum(f.count>=f.MIN_SAMPLES,axis=1).tolist(),'max_hot_K':np.max(f.hot,axis=1).tolist(),'max_cold_K':np.max(f.cold,axis=1).tolist()}
 if (i+1)%100==0:print(i+1,first,changes,last_f,flush=True)
result={'callbacks':len(rows),'V78_matches_original':len(rows),'V79_disabled_matches_V78':len(rows),'V79_enabled_valid':len(rows),'V79_enabled_different':changes,'first_changed_step':first,'feedback_callbacks':feedback_rows,'last_feedback':last_f,'V79_disabled_seconds':time_off,'V79_enabled_seconds':time_on,'warning':'Fixed V78 public-input trajectory only; later inputs do not respond to V79 commands. No loss claim.'}
a.out.write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
