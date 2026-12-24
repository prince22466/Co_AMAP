"""Independent predeclared Atlanta case, 36 scored hours, no controller changes."""
from pathlib import Path
import math,json,os,sys,random,re,hashlib,struct,argparse,time
from collections import Counter
import numpy as np
W=Path(__file__).resolve().parent
REPO=Path(os.environ['CO_AMAP_ROOT'])
sys.path.insert(0,str(REPO));sys.path.insert(0,str(W))
from Co_Kaggle.g8.rl.common import simulator as sim
DATA=sim.default_data_root();sys.path.insert(0,str(DATA));os.chdir(DATA)
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
import physical_audit as audit
p=argparse.ArgumentParser();p.add_argument('arm',choices=('v68','equal2','equal3','equal3_hold'));args=p.parse_args()
scenario='building_train_2/atlanta_3';start='2023-04-24 05:00';seed=240633;steps=432
out=W/args.arm;out.mkdir(exist_ok=True)
original=DATA/'smart_buildings/training_scenarios'/scenario/'config.gin'
content,n=re.subn(r"(?m)^start_timestamp = '[^']+'",f"start_timestamp = '{start}'",original.read_text());assert n==1
content,n=re.subn(r"(?m)^StochasticConvectionSimulator.seed = [0-9]+$",f"StochasticConvectionSimulator.seed = {seed+1}",content);assert n==1
content+=f"\nrandomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {seed}\n";cfg=out/'config.gin';cfg.write_text(content)
random.seed(seed);np.random.seed(seed)
t0=time.perf_counter();env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,original.parent);ac=env.action_spec()
path=REPO/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb' if args.arm=='v68' else W/(args.arm+'-frozen.ipynb')
pc=sim.load_controller(68,path=path);pol=pc(meta,ac)
actor=pol.actor
rooms=[f.replace('VAV_','room_').split('_zone_air_temperature_sensor')[0] for u in pol.baseline.ahus for z in u['zones'] for f in [meta['observation_field_names'][z['temperature']]]]
n=len(rooms); print(args,rooms[:3],n,flush=True)
rows=[];true=[];occ_digest=hashlib.sha256();act_digest=hashlib.sha256();tot=np.zeros(3);tail=np.zeros(4);meter=SimulatorEnergy()
room_def=np.zeros((steps,n));temps=np.zeros((steps,n));weighted=np.zeros((steps,3));hours=[]
raw=env.get_reward_info_and_response
rec=[]
def capture(*a,**kw):
 x=raw(*a,**kw);rec.append(x);return x
env.get_reward_info_and_response=capture
ob,_=env.reset();rec.clear();assert env.building.current_timestamp.strftime('%Y-%m-%d %H:%M')==start
met,events=audit.install(pol,env,args.arm);before_inv=audit.inventory(env)
act=[]
for t in range(steps):
 stamp=env.building.current_timestamp
 action=sim.validate_action(pol.get_action(ob),ac)
 u=action['continuous_action'].tobytes()+action['discrete_action'].tobytes()
 act.append(hashlib.sha256(u).hexdigest());act_digest.update(u)
 ob,rew,done,trunc,_=env.step(action);assert len(rec)==1;info,r=rec.pop();audit.observe(met,events)
 assert set(rooms)==set(info.zone_reward_infos) and len(rooms)==len(set(rooms))
 occ_now=np.array([info.zone_reward_infos[s].average_occupancy for s in rooms]);true.append(occ_now)
 occ_digest.update(occ_now.astype('f8').tobytes());meter.update(info)
 parts=sim.weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
 vals=np.array([parts[k] for k in ['comfort','energy','carbon']]); assert math.isclose(vals.sum(),-rew,rel_tol=1e-5,abs_tol=1e-7);tot+=vals
 weighted[t]=vals
 for i,s in enumerate(rooms):
  z=info.zone_reward_infos[s];temps[t,i]=z.zone_air_temperature
  if z.average_occupancy>0:
   d=z.heating_setpoint_temperature-z.zone_air_temperature;e=z.zone_air_temperature-z.cooling_setpoint_temperature
   tail[0]+=d>0;tail[1]+=e>0;tail[2]=max(tail[2],d);tail[3]=max(tail[3],e)
   room_def[t,i]=max(0,d,e)
 if (t+1)%12==0:hours.append(dict(stamp=str(stamp),t=t+1,scores=tot.tolist(),tail=tail.tolist(),meters=meter.report(),equal2_calls=actor.decisions.get('v70_equal_service',0)))
 if done or trunc:assert t==steps-1
 if (t+1)%72==0:print('tick',t+1,flush=True)
end_inv=audit.inventory(env);env.close()
np.savez_compressed(out/'traces.npz',y=np.array(true),room=np.array(rooms),temps=temps,deviations=room_def,weighted=weighted)
opening=slice(288,348) # second day 05:00–10:00
res=dict(scenario=scenario,arm=args.arm,start=start,seed=seed,steps=steps,scores=(tot/steps).tolist(),loss=tot.sum()/steps,tail=tail.tolist(),meters=meter.report(),occ=occ_digest.hexdigest(),actions=act_digest.hexdigest(),notebook_sha=hashlib.sha256(path.read_bytes()).hexdigest(),config_sha=hashlib.sha256(content.encode()).hexdigest(),occupied_roomsteps=int(np.sum(np.array(true)>0)),room_K_steps=float(room_def.sum()),worst_room_K_steps=float(room_def.sum(axis=0).max()),opening_K_steps=float(room_def[opening].sum()),opening_worst_room_K_steps=float(room_def[opening].sum(axis=0).max()),opening_max_K=float(room_def[opening].max()),elapsed=time.perf_counter()-t0,hours=hours,equal2_calls=actor.decisions.get('v70_equal_service',0),tank_hold_steps=getattr(actor,'tank_hold_steps',0),start_inventory=before_inv,end_inventory=end_inv,physical_audit=dict(met),instant_boiler=actor.instant_boiler)
(out/'result.json').write_text(json.dumps(res,indent=2));(out/'actions.json').write_text(json.dumps(act));print({k:v for k,v in res.items() if k!='hours'},flush=True)
