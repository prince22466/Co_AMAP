"""One causal deployment arm or separate unattainable information diagnostic. No reward inserted in deployment."""
from pathlib import Path
import math, json, os, sys, random, re, hashlib, struct, argparse
import numpy as np
W=Path(__file__).resolve().parent
REPO=Path(os.environ['CO_AMAP_ROOT']).resolve()
sys.path.insert(0,str(REPO))
from Co_Kaggle.g8.rl.common import simulator as sim
DATA=sim.default_data_root(); sys.path.insert(0,str(DATA));os.chdir(DATA)
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
def make_config(path,start,seed):
    content,n=re.subn(r"(?m)^start_timestamp = '[^']+'",f"start_timestamp = '{start}'",path.read_text())
    assert n==1
    content,n=re.subn(r"(?m)^StochasticConvectionSimulator.seed = [0-9]+$",f"StochasticConvectionSimulator.seed = {seed+1}",content)
    assert n==1 and "randomized_occupancy/RandomizedArrivalDepartureOccupancy:" in content
    return content+f"\nrandomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {seed}\n"

from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('meter',REPO/'Co_Kaggle/g8/rl/p24/energy_meter.py')
mm=module_from_spec(spec);spec.loader.exec_module(mm)
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('scenario');p.add_argument('start');p.add_argument('seed',type=int);p.add_argument('steps',type=int);p.add_argument('arm',choices=['native','diag','learn']);args=p.parse_args()
out=W/args.name;out.mkdir(exist_ok=True)
original=DATA/'smart_buildings/training_scenarios'/args.scenario/'config.gin'
cfg=out/'config.gin';cfg.write_text(make_config(original,args.start,args.seed))
random.seed(args.seed);np.random.seed(args.seed)
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,original.parent); ac=env.action_spec()
path=REPO/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb' if args.arm!='learn' else W/os.environ.get('V70_MENU_NOTEBOOK','candidate.ipynb')
pc=sim.load_controller(68,path=path); pol=pc(meta,ac)
actor=pol.actor
rooms=[f.replace('VAV_','room_').split('_zone_air_temperature_sensor')[0] for u in pol.baseline.ahus for z in u['zones'] for f in [meta['observation_field_names'][z['temperature']]]]
n=len(rooms); print(args,rooms[:3],n,flush=True)
rows=[];true=[];occ_digest=hashlib.sha256();act_digest=hashlib.sha256();tot=np.zeros(3);tail=np.zeros(4);meter=mm.SimulatorEnergy(); nh=0
raw=env.get_reward_info_and_response
rec=[]
def capture(*a,**kw):
 x=raw(*a,**kw);rec.append(x);return x
env.get_reward_info_and_response=capture
old=actor.targets
def context(b,now,soon,people):
 global lastf,nh
 l,h=old(b,now,soon,people)
 r=actor.response;g=r.gain
 # direct observed/model quantities at t; future sensors or occupancies never in features
 x=np.column_stack(np.broadcast_arrays(people,actor.ctx_hod,now,r.innovation,r.last_delta,r.last_power,r.gain,r.memory,r.sigma,r.stable,r.last, np.asarray(r.pending[1]),np.asarray(r.observed[1])))
 lastf=x.copy()
 # Diagnostic relaxation only, from evaluation truth last time step, never a submission option.
 if args.arm=='diag' and now and people>0 and actor.departures is not None and len(true)>0:
  vac=true[-1]==0; nh+=vac.sum()
  l=np.where(vac,b.comfort[0]-actor.vacant_widen_k,l);h=np.where(vac,b.comfort[1]+actor.vacant_widen_k,h)
 return l,h
actor.targets=context
ob,_=env.reset();rec.clear();lastf=None
for t in range(args.steps):
 lastf=None
 action=sim.validate_action(pol.get_action(ob),ac)
 rows.append(lastf if lastf is not None else np.zeros((n,13))*np.nan)
 act_digest.update(action['continuous_action'].tobytes()+action['discrete_action'].tobytes())
 ob,rew,done,trunc,_=env.step(action);assert len(rec)==1;info,r=rec.pop()
 if t==0:print('mapping example:',list(info.zone_reward_infos)[:3],flush=True)
 assert set(rooms)==set(info.zone_reward_infos) and len(rooms)==len(set(rooms))
 occ_now=np.array([info.zone_reward_infos[s].average_occupancy for s in rooms]);true.append(occ_now)
 occ_digest.update(occ_now.astype('f8').tobytes());meter.update(info)
 parts=sim.weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
 vals=np.array([parts[k] for k in ['comfort','energy','carbon']]); assert math.isclose(vals.sum(),-rew,rel_tol=1e-5,abs_tol=1e-7);tot+=vals
 for z in info.zone_reward_infos.values():
  if z.average_occupancy>0:
   d=z.heating_setpoint_temperature-z.zone_air_temperature;e=z.zone_air_temperature-z.cooling_setpoint_temperature
   tail[0]+=d>0;tail[1]+=e>0;tail[2]=max(tail[2],d);tail[3]=max(tail[3],e)
 if done or trunc:assert t==args.steps-1
 if (t+1)%144==0:print('tick',t+1,flush=True)
env.close()
np.savez_compressed(out/'traces.npz',f=np.array(rows),y=np.array(true),room=np.array(rooms))
res=dict(scenario=args.scenario,arm=args.arm,start=args.start,seed=args.seed,steps=args.steps,scores=(tot/args.steps).tolist(),loss=tot.sum()/args.steps,tail=tail.tolist(),meters=meter.report(),occ=occ_digest.hexdigest(),actions=act_digest.hexdigest(),n_diag_extra_roomsteps=int(nh),deployed_room_count=int(getattr(actor,"v70_room_count",0)),supported_room_count=int(getattr(actor,"support70",0)))
(out/'result.json').write_text(json.dumps(res,indent=2));print(res,flush=True)
