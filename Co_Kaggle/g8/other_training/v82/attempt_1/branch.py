"""Matched physical implications of rejected duty-cycle candidates.
Only one forced first action; native continuation, identical simulator state.
The evaluator observes loss and selects retrospective probe times, never
supplies them to the controller.
"""
import json,random,sys,os,time,socket,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--deadline',type=float,required=True)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--baseline-trace',type=Path,required=True)
parser.add_argument('--notebook',type=Path,required=True)
parser.add_argument('--indices',type=Path,required=True)
parser.add_argument('--probe',choices=('pulse','direct_off'),required=True)
args=parser.parse_args()
deadline=args.deadline;out=args.out.resolve();out.mkdir(exist_ok=False,parents=True)
root=Path.cwd().resolve();r=root;p=Path(__file__).resolve().parent
assert time.time()<deadline
ref=[json.loads(l)for l in args.baseline_trace.open()]
indices=json.loads(args.indices.read_text());assert len(indices)>0 and max(indices)+24<=len(ref)
indices=sorted(set(indices));(out/'selection.json').write_text(json.dumps(indices))
nb=args.notebook.resolve()
data=root/'Co_Kaggle/g8/competition_material/Data';os.chdir(data)
sys.path[:0]=[str(data),str(root)]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action,weighted_losses
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin'
random.seed(184271);np.random.seed(184271)
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
cl=load_controller(81,path=nb)
g=cl.get_action.__globals__;g['V82_A1_MODE']='off';g['V82_A1_FORCE']=None;pol=cl(meta,spec);obs,_=env.reset()
keys=('total','energy','carbon','comfort','fan_kWh','chiller_kWh')
def act(o):return validate_action(pol.get_action(o.copy()),spec)
def step(action,i):
 o,rew,done,trunc,_=env.step(action);info,resp=env.get_reward_info_and_response()
 parts=weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
 zz=[info.zone_reward_infos[k]for k in sorted(info.zone_reward_infos)]
 q=dict(timestamp=str(env.current_simulation_timestamp),total=-float(rew),energy=float(parts['energy']),carbon=float(parts['carbon']),comfort=float(parts['comfort']),fan_kWh=sum(float(v.blower_electrical_energy_rate)for v in info.air_handler_reward_infos.values())/12000.,chiller_kWh=sum(abs(float(v.air_conditioning_electrical_energy_rate))for v in info.air_handler_reward_infos.values())/12000.,peak_excursion=max([max(0.,q.heating_setpoint_temperature-q.zone_air_temperature,q.zone_air_temperature-q.cooling_setpoint_temperature)for q in zz if q.average_occupancy>0]or[0.]),room_occ=[float(q.average_occupancy)for q in zz],action={k:v.tolist()for k,v in action.items()})
 assert q['timestamp']==ref[i]['timestamp'] and q['room_occ']==ref[i]['room_occ']
 return o,q
def arm(i,kind,o):
 try:
  g['V82_A1_MODE']='pulse_relaxed' if args.probe=='pulse' else 'direct_off_probe';g['V82_A1_FORCE']=kind if args.probe=='pulse' else int(kind);g['V82_A1_COUNTER'].clear()
  first=act(o);same={k:v.tolist()for k,v in first.items()}==ref[i]['action']
  ctr=dict(g['V82_A1_COUNTER']);g['V82_A1_MODE']='off';g['V82_A1_FORCE']=None
  rr=[];o,q=step(first,i);rr.append(q)
  if same:rr.extend(ref[i+1:i+24])
  else:
   for j in range(1,24):
    if time.time()>deadline-30:break
    o,q=step(act(o),i+j);rr.append(q)
  result={'step':i,'kind':kind,'same':same,'steps':len(rr),'counters':ctr,'horizons':{}}
  for h in (1,6,12,24):
   if len(rr)>=h:result['horizons'][str(h)]={k:sum(z[k]-b[k]for z,b in zip(rr[:h],ref[i:i+h]))for k in keys}|{'peak_extra_K':max(z['peak_excursion']for z in rr[:h])-max(z['peak_excursion']for z in ref[i:i+h])}
  (out/f'{i}_{kind}.json').write_text(json.dumps(result));os._exit(0)
 except BaseException:
  (out/f'{i}_{kind}_error.txt').write_text(traceback.format_exc());os._exit(1)
start=time.monotonic();done=0
for i in range(max(indices)+1):
 if time.time()>deadline-90:break
 if i in indices:
  for kind in (('pulse_','off') if args.probe=='pulse' else ('0','1','2')):
   pid=os.fork()
   if pid==0:arm(i,kind,obs)
   _,status=os.waitpid(pid,0);print('branch',i,kind,status,flush=True)
   if status:raise RuntimeError('branch failure')
 obs,q=step(act(obs),i)
 assert q['action']==ref[i]['action'] and abs(q['total']-ref[i]['total'])<1e-9,(i,'parent parity',q['total'],ref[i]['total'])
 done+=1
 if i%144==143:print('parent',i+1,time.monotonic()-start,flush=True)
(out/'receipt.json').write_text(json.dumps({'reference_steps':done,'selected':indices,'seconds':time.monotonic()-start,'complete':done>max(indices)}))
env.close()
