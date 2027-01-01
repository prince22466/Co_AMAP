"""Same-state single-AHU counterfactual motifs, common incumbent recovery.
Parent verifies permanent exact baseline before and after each fork.
Only evaluator reads true occupancy and scoring. Children return aggregate
effect, never evaluator state or raw readings to deployed selector.
"""
import argparse,collections,hashlib,json,math,os,random,sys,time,traceback,socket,fcntl
from pathlib import Path
from datetime import datetime
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=4109)
p.add_argument('--stride',type=int,default=24);p.add_argument('--horizon',type=int,default=36)
p.add_argument('--mode',choices=('smoke','bank'),default='bank')
p.add_argument('--max-anchors',type=int,default=100);p.add_argument('--workers',type=int,default=3)
p.add_argument('--deadline',type=float);p.add_argument('--seed',type=int,default=184271);p.add_argument('--start',type=int,default=0)
a=p.parse_args()
R=Path(__file__).parent.resolve();root=R.parent;repo=root/'repo';out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
inv=json.loads((root/'attempt_5/compute.json').read_text())
assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and 1<=a.workers<=min(3,inv['max_parallel']-1)
deadline=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
if a.deadline is not None:deadline=min(deadline,a.deadline)
assert time.time()<deadline-60
lock=(R/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
data=repo/'Co_Kaggle/g8/competition_material/Data'
os.chdir(data);sys.path[:0]=[str(data),str(repo)]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action,weighted_losses
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
sys.path.insert(0,str(root/'attempt_5'))
from energy_balance import install
install('stock')
random.seed(a.seed);np.random.seed(a.seed)
cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin'
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
nb=repo/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb'
cl=load_controller(81,path=nb);g=cl.get_action.__globals__
exec(compile((R/'branch_policy.py').read_text(),'branch_policy.py','exec'),g)
bc=g['BRANCH_CONTROL'];pol=cl(meta,spec);obs,_=env.reset()
ref=[json.loads(l)for l in (root/'attempt_5/SG7_base_stock/trace.jsonl').open()]
assert len(ref)>=a.steps
def step(ob,i):
 action=validate_action(pol.get_action(ob.copy()),spec)
 nxt,rew,done,trunc,_=env.step(action)
 info,resp=env.get_reward_info_and_response()
 rooms=sorted(info.zone_reward_infos);zs=[info.zone_reward_infos[z]for z in rooms]
 occ=[float(q.average_occupancy)for q in zs]
 timestamp=str(env.current_simulation_timestamp)
 assert occ==ref[i]['room_occ'] and timestamp==ref[i]['timestamp'],('exogenous mismatch',i)
 parts=weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
 peak=max([max(0.,q.heating_setpoint_temperature-q.zone_air_temperature,q.zone_air_temperature-q.cooling_setpoint_temperature)for q in zs if q.average_occupancy>0]or[0.])
 vals=np.array([-float(rew),float(parts['energy']),float(parts['carbon']),float(parts['comfort'])])
 delta=vals-np.array([ref[i][k]for k in ('total','energy','carbon','comfort')])
 same={k:v.tolist()for k,v in action.items()}==ref[i]['action']
 return nxt,delta,same,float(peak),[float(q.zone_air_temperature)for q in zs]
def atomic(path,x):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(path)
def child(i,unit,mode,K):
 # Parent has not consumed current reading, hence identical simulator/actor
 # and RNG state. This is diagnostic only and never the live evaluator.
 name=f'{i:04d}-{unit}-{mode}-{K}'
 try:
  ob=obs.copy();tot=np.zeros(4);changed=0;motifchanges=0;maxpeak=0.;peak_extra=0.;features=None;debt=0.;frames=[];last=None
  for j in range(a.horizon):
   if time.time()>deadline-30:raise TimeoutError('compute cutoff')
   bc['mode']=mode if j<K else None;bc['unit']=unit;bc['record']={} if j==0 else None
   before=sum(v for k,v in g['V82_COUNTER'].items()if k.startswith('branch_selected_'))
   ob,delta,same,peak,temps=step(ob,i+j)
   after=sum(v for k,v in g['V82_COUNTER'].items()if k.startswith('branch_selected_'))
   motifchanges+=int(after>before);changed+=int(not same);tot+=delta;maxpeak=max(maxpeak,peak);peak_extra=max(peak_extra,peak-ref[i+j]['peak_excursion'])
   if j==0:features=bc['record'].get(unit);bc['record']=None
   if j+1 in (1,4,12,24,36,a.horizon):
    debt=float(np.max(np.abs(np.asarray(temps)-np.asarray(ref[i+j]['room_temp']))))
    frames.append(dict(steps=j+1,delta=tot.tolist(),changed=changed,peak_extra_K=peak_extra,terminal_temp_difference_K=debt))
   if j==0 and features is None:break
   # With no selected modification during the entire intervention, exact
   # parent trajectory means there is no useful variation to evaluate.
   if j==K-1 and motifchanges==0:
    assert changed==0;break
  atomic(out/(name+'.json'),dict(step=i,unit=unit,mode=mode,intervention_steps=K,features=features,frames=frames,changed=changed,motifchanges=motifchanges,peak_K=maxpeak,complete=(j+1==a.horizon),error=None))
 except BaseException:
  atomic(out/(name+'.json'),dict(step=i,unit=unit,mode=mode,intervention_steps=K,error=traceback.format_exc()))
 finally:os._exit(0)
start=time.monotonic();anchors=0;branches=0;error=0;parents=0;eligible=0
# Stable sampling uses only public readout time / prior native command flow.
# Offset stagger across days avoids targeting one room or exact fixed minute.
def jobs(i):
 actor=pol.actor
 flow=getattr(actor,'prev_ahu_cmd_flow',None);ctxnow=getattr(actor,'ctx_now',False);ctxsoon=getattr(actor,'ctx_soon',False)
 if flow is None or not any(float(x)>1e-8 for x in flow) or not (ctxnow or ctxsoon):return []
 h=float(getattr(actor,'ctx_hod',0.));mor=actor.baseline.morning;eve=actor.baseline.evening
 opening=h<mor+1.25;closing=h>eve-3.0
 # Oversample high-value transition states without consulting actual scores.
 if opening or closing:
  chosen=(i+3*(i//288))%max(6,a.stride//2)==0
 else:chosen=(i+5*(i//288))%a.stride==0
 if not chosen:return []
 idx=[j for j,x in enumerate(flow)if float(x)>1e-8]
 # Rotate groups and motifs, independent of room identity and outcome.
 if a.mode=='smoke':return [(idx[0],x,1)for x in ('light','warm','off','reserve')]
 modes=list(g['MOTIFS'])
 order=[idx[(i//max(1,a.stride))%len(idx)]]
 if opening or closing:order=idx
 js=[]
 for u in order:
  # Some branches apply four or twelve steps, others a one-step probe.
  for k,mode in enumerate(modes):
   K=1 if mode in ('off','local') else 4
   js.append((u,mode,K))
 return js
try:
 for i in range(a.steps):
  if i%48==0:atomic(out/'progress.json',dict(parent_steps=parents,anchors=anchors,branches=branches,errors=error,elapsed_s=time.monotonic()-start,status='running'))
  if time.time()>deadline-60:break
  if i>=a.start and i+a.horizon<=a.steps and anchors<a.max_anchors:
   js=jobs(i)
   if js:
    anchors+=1
    for j in range(0,len(js),a.workers):
     if time.time()>deadline-60:break
     pp=[]
     for unit,mode,K in js[j:j+a.workers]:
      pid=os.fork()
      if pid==0:child(i,unit,mode,K)
      pp.append(pid);branches+=1
     for pid in pp:
      _,rc=os.waitpid(pid,0)
      if rc!=0:error+=1
    print('anchor',i,anchors,branches,flush=True)
  bc['mode']=None;bc['unit']=None;bc['record']=None
  obs,delta,same,peak,_=step(obs,i)
  if not same or abs(delta[0])>1.e-10:raise RuntimeError(('baseline divergence',i,same,delta.tolist()))
  parents+=1
  if a.mode=='smoke' and anchors>=a.max_anchors:break
finally:
 state=dict(parent_steps=parents,anchors=anchors,branches=branches,errors=error,elapsed_s=time.monotonic()-start,status='complete'if parents==a.steps or a.mode=='smoke' else 'prefix')
 atomic(out/'progress.json',state);print(state,flush=True);env.close();lock.close()
