"""Matched V70 physical control test on registered development cases; simulator truth used after get_action only."""
from pathlib import Path
import sys, os, random, json, struct, hashlib, subprocess, re, time
from collections import Counter
import numpy as np
W=Path(__file__).resolve().parent
R=Path(os.environ['CO_AMAP_ROOT'])
D=R/'Co_Kaggle/g8/competition_material/Data'
sys.path[:0]=[str(R), str(D)]
from Co_Kaggle.g8.rl.common import simulator as sim
from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
import warm_audit as service
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
def sha(x):return hashlib.sha256(x).hexdigest()
C=dict(a7mild=('building_train_7/atlanta_8','2023-03-06 06:00'),a1=('building_train_1/atlanta_2','2023-03-06 05:00'),a1audit=('building_train_1/atlanta_2','2023-04-04 06:00'),p1=('building_train_1/phoenix_5','2023-07-17 05:00'),a4=('building_train_4/atlanta_5','2023-07-10 05:00'),p2=('building_train_2/phoenix_6','2023-08-28 05:00'),p7=('building_train_7/phoenix_3','2023-04-24 05:00'))
def run(case,version,n,seed=440031):
 path=W/(version+'.ipynb') if version not in ('v68','v67') else R/('Co_Kaggle/g8/submissions/submission-nb - Version '+version[1:]+'.ipynb')
 out=W/'runs'/(case+'-'+version+'-'+str(n))
 out.mkdir(exist_ok=True,parents=True)
 cfg0=D/'smart_buildings/training_scenarios'/C[case][0]/'config.gin'
 t=C[case][1]
 src,b=re.subn(r"(?m)^start_timestamp = '[^']+'",f"start_timestamp = '{t}'",cfg0.read_text());assert b==1
 src,b=re.subn(r'(?m)^StochasticConvectionSimulator.seed = [0-9]+$',f'StochasticConvectionSimulator.seed = {seed+1}',src);assert b==1
 src+=f'\nrandomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {seed}\n'
 cfg=out/'config.gin';cfg.write_text(src)
 os.chdir(D);np.random.seed(seed);random.seed(seed)
 start=time.perf_counter(); env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
 acts=env.action_spec();pol=sim.load_controller(68,path=path)(create_building_meta_data(env,cfg0.parent),acts);o,_=env.reset()
 assert env.building.current_timestamp.strftime('%Y-%m-%d %H:%M')==t
 native=env.get_reward_info_and_response
 rec=[]
 def log(*a,**kw):
  v=native(*a,**kw);rec.append(v);return v
 env.get_reward_info_and_response=log
 met,events=service.install(pol,env,version); start_inventory=service.inventory(env)
 no_flow_gas=0.; meters=SimulatorEnergy(); loss=Counter();occ=hashlib.sha256();acth=[];room=Counter();recs=[]; flags={}; audit=[]
 for i in range(n):
  a=sim.validate_action(pol.get_action(o),acts);acth.append(sha(a['continuous_action'].tobytes()+a['discrete_action'].tobytes()));o,r,te,tr,_=env.step(a)
  assert len(rec)==1 and not (te or tr)
  service.observe(met,events)
  info,y=rec.pop();meters.update(info);
  if env.building.simulator.hvac.hot_water_system.total_flow_rate<=1e-10:
   no_flow_gas+=sum(z.natural_gas_heating_energy_rate for z in info.boiler_reward_infos.values())/12000.
  parts=sim.weighted_losses(y.normalized_productivity_regret,y.normalized_energy_cost,y.normalized_carbon_emission,env.reward_function.weights);assert np.isclose(sum(parts.values()),-r,rtol=1e-6,atol=1e-8)
  loss.update(parts);cold=hot=0
  for k,z in sorted(info.zone_reward_infos.items()):
   occ.update(k.encode()+b'\0'+struct.pack('!d',z.average_occupancy))
   if z.average_occupancy>0:
    room['occupied']+=1
    cold+=z.zone_air_temperature<z.heating_setpoint_temperature;hot+=z.zone_air_temperature>z.cooling_setpoint_temperature
    room['worst_cold_K']=max(room['worst_cold_K'],z.heating_setpoint_temperature-z.zone_air_temperature)
    room['worst_hot_K']=max(room['worst_hot_K'],z.zone_air_temperature-z.cooling_setpoint_temperature)
  room['cold']+=cold;room['hot']+=hot
  if i%12==11:recs.append(dict(t=i+1,total=sum(loss.values()),**dict(loss),rooms=dict(room),meters=meters.report(),tank_K=pol.actor.ctx_tank,water_command_K=pol.actor.last_tank_cmd,tank_hold_steps=getattr(pol.actor,'tank_hold_steps',0),decisions=pol.actor.decisions.copy()))
  if i%60==59:
   (out/'progress.json').write_text(json.dumps(dict(t=i+1,total=sum(loss.values()),elapsed=time.perf_counter()-start)))
   print('step',i+1,flush=True)
 with (out/'actions.json').open('w') as f:json.dump(acth,f)
 m=dict(scenario=C[case][0],date=t,seed=seed,steps=n,loss_mean=sum(loss.values())/n,parts_sum=dict(loss),rooms=dict(room),meters=meters.report(),occ=occ.hexdigest(),action_sha=sha(''.join(acth).encode()),elapsed=time.perf_counter()-start,notebook_sha=sha(path.read_bytes()),config_sha=sha(src.encode()),physical_audit=dict(met),tank_hold_steps=getattr(pol.actor,'tank_hold_steps',0),start_inventory=start_inventory,end_inventory=service.inventory(env),decisions=pol.actor.decisions.copy(),hours=recs)
 (out/'receipt.json').write_text(json.dumps(m,indent=2));env.close()
 print({k:v for k,v in m.items() if k not in ('hours','decisions')},flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
