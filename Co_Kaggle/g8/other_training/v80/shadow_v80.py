"""Matched archived readings; compare enabled branches at the same live policy state."""
import argparse,json,os,random,sys,time,tempfile,hashlib
from pathlib import Path
import numpy as np
from collections import Counter

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--notebook',required=True,type=Path)
 p.add_argument('--repo',required=True,type=Path)
 p.add_argument('--trace',required=True,type=Path)
 p.add_argument('--output',required=True,type=Path)
 p.add_argument('--steps',type=int,default=1420)
 p.add_argument('--audit-only',action='store_true')
 p.add_argument('--deadline',type=float,required=True)
 a=p.parse_args()
 nb=a.notebook.resolve();loaded_sha=hashlib.sha256(nb.read_bytes()).hexdigest();repo=a.repo.resolve();data=repo/'Co_Kaggle/g8/competition_material/Data'
 trace=a.trace.resolve();output=a.output.resolve()
 os.chdir(data);sys.path[:0]=[str(data),str(repo)]
 from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
 from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
 cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin'
 random.seed(184271);np.random.seed(184271);env=load_hybrid_environment(cfg);env.metrics_path=None
 try:
  env._occupancy_normalization_constant=125.
  meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
 finally:env.close()
 cls=load_controller(80,path=nb);g=cls.get_action.__globals__;pol=cls(meta,spec)
 assert 'V80_EQUIV_ENABLED' in g and 'V80_PASSIVE_ENABLED' in g
 defaults={k:g[k] for k in ('V80_EQUIV_ENABLED','V80_PASSIVE_ENABLED')}
 def run(eq,pa,obs):
  g.update(V80_EQUIV_ENABLED=eq,V80_PASSIVE_ENABLED=pa)
  actor=pol.actor
  old=Counter(getattr(actor,'decisions',{}))
  act=validate_action(pol.get_action(obs.copy()),spec)
  after=Counter(getattr(actor,'decisions',{}))
  delta={k:int(v) for k,v in (after-old).items() if 'v80' in str(k) or 'equiv_cold' in str(k)}
  delta.update({k:int(v) for k,v in getattr(actor,'_v73_planner_diag',{}).items() if 'v80' in str(k) or 'equiv_cold' in str(k)})
  return {'action':{k:x.tolist() for k,x in act.items()},'notes':delta}
 def branch(eq,pa,obs):
  fd,path=tempfile.mkstemp(dir=output.parent,prefix='fork-');os.close(fd)
  pid=os.fork()
  if pid==0:
   try:
    with open(path,'w') as w:json.dump(run(eq,pa,obs),w,allow_nan=False)
    os._exit(0)
   except BaseException:
    import traceback;traceback.print_exc();os._exit(1)
  _,st=os.waitpid(pid,0)
  try:
   if st!=0:raise RuntimeError(('fork exit',st))
   return json.loads(Path(path).read_text())
  finally:os.unlink(path)
 def sampled(i,t):
  h=t[11:16]
  # Deterministic varied opening, midday, and closing; sparse to bound cost.
  return i%96==0 or (h in ('06:05','06:10','12:00','17:00','17:30','18:00','18:30','18:55'))
 audit_counts=Counter()
 def audit(label,data):
  audit_counts[label]+=1
  if label=='primary_choice':
   if not data['off_present']:reason='off_absent'
   elif not data['off_finite']:reason='off_nonfinite_veto'
   elif not data['selected_run']:reason='off_selected'
   elif data['best_before_gain']=='coast_off':reason='off_gain_hurdle'
   else:reason='off_outscored'
   audit_counts['primary_choice_'+reason]+=1
 if a.audit_only:
  g['V80_PASSIVE_AUDIT']=audit
 out=output.open('w',buffering=1)
 matched=0;tested=0;counts=Counter();started=time.monotonic()
 for line in trace.open():
  if time.time()>a.deadline:break
  q=json.loads(line);i=q['step'];t=q['simulated_timestamp_after']
  obs=np.asarray(q['request']['readings_normalized'],np.float32)
  if i>=a.steps:break
  expected=q['gateway_action']
  if not a.audit_only and sampled(i,t):
   variants={}
   for name,flags in [('disabled',(False,False)),('equiv',(True,False)),('passive',(False,True)),('both',(True,True))]:
    if time.time()>a.deadline:break
    variants[name]=branch(*flags,obs)
   if len(variants)==4:
    assert variants['disabled']['action']==expected,('fork control mismatch',i)
    for name,qv in variants.items():
     counts[name+'_changed']+=qv['action']!=expected
     counts.update({name+'_'+k:v for k,v in qv['notes'].items()})
    out.write(json.dumps({'step':i,'time':t,'variants':variants})+'\n');tested+=1
  actual=run(False,False,obs)
  assert actual['action']==expected,('disabled parity',i)
  matched+=1
  if matched%250==0:print('matched',matched,'sampled',tested,flush=True)
 out.close()
 assert hashlib.sha256(nb.read_bytes()).hexdigest()==loaded_sha, 'notebook changed during replay'
 summary={'matched_steps':matched,'sampled_states':tested,'counts':dict(counts),'defaults':defaults,'elapsed_seconds':time.monotonic()-started,'notebook_sha256':loaded_sha,'no_physical_simulator_steps':True,'audit_only':a.audit_only,'audit_counts':dict(audit_counts)}
 output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
