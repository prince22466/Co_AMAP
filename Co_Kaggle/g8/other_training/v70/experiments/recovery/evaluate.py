"""Verification-only competition simulator (actual building reward / raw meters)."""
import argparse,json,sys,tempfile,random,hashlib,struct,math
from pathlib import Path
import numpy as np
import os,re
REPO=Path(os.environ.get("CO_AMAP_ROOT", ".")).resolve()
if not (REPO/"Co_Kaggle/g8/rl/common").is_dir():
 raise ValueError("Set CO_AMAP_ROOT to the checked-out Co_AMAP root")
sys.path.insert(0,str(REPO))
def check(ok, msg):
    if not ok:
        raise ValueError(msg)
def digest(value):
    """Include observation names, dtype, shape and values in parity checks."""
    h = hashlib.sha256()
    if isinstance(value, dict):
        for key in sorted(value):
            h.update(key.encode() + b"\0" + digest(value[key]).encode())
    else:
        arr = np.asarray(value)
        h.update(arr.dtype.str.encode() + str(arr.shape).encode() + arr.tobytes())
    return h.hexdigest()
def make_config(path, start, seed):
    content, n = re.subn(r"(?m)^start_timestamp = '[^']+'", f"start_timestamp = '{start}'",
                         path.read_text(encoding="utf-8"))
    check(n == 1, "start_timestamp binding missing/ambiguous")
    content, n = re.subn(r"(?m)^StochasticConvectionSimulator.seed = [0-9]+$",
                         f"StochasticConvectionSimulator.seed = {seed+1}", content)
    check(n == 1 and "randomized_occupancy/RandomizedArrivalDepartureOccupancy:" in content,
          "unsupported RNG configuration")
    return content + f"\nrandomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {seed}\n"
from Co_Kaggle.g8.rl.common import simulator as sim
sys.path.insert(0,str(sim.default_data_root()))
sys.path.insert(0,str(REPO/'Co_Kaggle/g8/rl/p24'))
from energy_meter import SimulatorEnergy
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
def main():
 p=argparse.ArgumentParser();p.add_argument('scenario');p.add_argument('policy');p.add_argument('steps',type=int);p.add_argument('name');p.add_argument('--start',default='2023-02-13 04:00');p.add_argument('--seed',type=int,default=705511); p.add_argument('--trace',action='store_true');p.add_argument('--out-dir',type=Path,default=Path.cwd()); a=p.parse_args();a.out_dir=a.out_dir.resolve();a.out_dir.mkdir(exist_ok=True,parents=True)
 data=sim.default_data_root();src=data/'smart_buildings/training_scenarios'/a.scenario/'config.gin'; nb=(REPO/'Co_Kaggle/g8/submissions'/f'submission-nb - Version {a.policy}.ipynb' if a.policy.isdigit() else Path(a.policy)); cls=sim.load_controller(68,path=nb); np.random.seed(a.seed);random.seed(a.seed)
 with tempfile.TemporaryDirectory() as tmp,sim.simulator_working_directory(data):
  cfg=Path(tmp)/'config.gin';cfg.write_text(make_config(src,a.start,a.seed)); env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.;spec=env.action_spec();meta=create_building_meta_data(env,src.parent);policy=cls(meta,spec);records=[]; f=env.get_reward_info_and_response
  def rec(*args,**kwargs):
   res=f(*args,**kwargs);records.append(res);return res
  env.get_reward_info_and_response=rec; obs,_=env.reset();records.clear();meter=SimulatorEnergy();tot=np.zeros(3);oc=hashlib.sha256();acthash=hashlib.sha256(); cold=hot=nocc=0;worstcold=worsthot=0.;trace=[]; pgroup={}; buckets={};ts=[]
  for t in range(a.steps):
   action=sim.validate_action(policy.get_action(obs),spec); act=action['discrete_action'];c=action['continuous_action'];obs,reward,done,trunc,_=env.step(action);assert len(records)==1 and (t==a.steps-1 or not (done or trunc));info,r=records.pop();parts=sim.weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights);cost=np.array([parts['energy'],parts['carbon'],parts['comfort']]);assert math.isclose(cost.sum(),-reward,abs_tol=1e-8,rel_tol=1e-7);tot+=cost;meter.update(info);acthash.update(digest(action).encode());zdata=[(n,z.average_occupancy,z.zone_air_temperature,z.heating_setpoint_temperature,z.cooling_setpoint_temperature) for n,z in sorted(info.zone_reward_infos.items())];oc.update(str([(x[0],x[1]) for x in zdata]).encode());occupied=[z for z in zdata if z[1]>0];nocc+=len(occupied);cold+=sum(z[2]<z[3] for z in occupied);hot+=sum(z[2]>z[4] for z in occupied);wc=max([0]+[z[3]-z[2] for z in occupied]);wh=max([0]+[z[2]-z[4] for z in occupied]);worstcold=max(worstcold,wc);worsthot=max(worsthot,wh)
   if hasattr(policy.actor,'ctx_now'):
    keys=('vacant' if not occupied else 'occupied')+('_fanon' if np.any(act[:-1]) else '_fanoff')
    ar=buckets.setdefault(keys,[0.,0.,0.,0.,0.]);ar[0]+=1;ar[1]+=cost[0];ar[2]+=cost[1];ar[3]+=cost[2];ar[4]+=sum(x.natural_gas_heating_energy_rate for x in info.boiler_reward_infos.values())/12000.
   if a.trace: trace.append([t,cost.tolist(),act.tolist(),c.tolist(),zdata,getattr(policy.actor,'ctx_tank',None),getattr(policy.actor,'ctx_outdoor',None),wc,wh])
   if (t+1)%288==0:print(t+1,(tot/(t+1)).tolist(),flush=True)
  result={'policy':str(nb),'sha256':hashlib.sha256(nb.read_bytes()).hexdigest(),'scenario':a.scenario,'config_sha':hashlib.sha256(cfg.read_bytes()).hexdigest(),'start':a.start,'seed':a.seed,'steps':a.steps,'mean_loss':float(tot.sum()/a.steps),'components':dict(zip(['energy','carbon','comfort'],(tot/a.steps).tolist())), 'meters':meter.report(),'cold':int(cold),'hot':int(hot),'worst_cold':worstcold,'worst_hot':worsthot,'occupied':nocc,'occupancy_hash':oc.hexdigest(),'action_hash':acthash.hexdigest(),'decisions':getattr(policy.actor,'decisions',{}),'buckets':buckets}
  (a.out_dir/(a.name+'.json')).write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True);env.close()
  if a.trace:
   import gzip
   with gzip.open(a.out_dir/(a.name+'-trace.json.gz'),'wt') as f:json.dump(trace,f,default=lambda v:np.asarray(v).tolist())
if __name__=='__main__':main()
