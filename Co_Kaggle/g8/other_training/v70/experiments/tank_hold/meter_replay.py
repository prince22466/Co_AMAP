"""One single-worker, unmodified V68 development replay with diagnostic meters.
No diagnostic reading or simulator state used for controller decisions. Requires
C6 collector to reconstruct exact config, and verifies all archived action,
observation and meter values to ensure non-interference before reporting.
"""
import argparse, datetime as dt, hashlib, importlib.util, json, os, random, sys, tempfile
from pathlib import Path
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[x]='1'
import numpy as np
from audit import literals,price_coeffs,sha

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--collector',type=Path,required=True);p.add_argument('--case',choices=['va12','va45','vf11','vf22','vf77','vp26','vp48','vp73'],required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=a.archive/a.case; rec=json.loads((d/'receipt.json').read_text()); scenario=rec['scenario'];assert scenario.split('/')[0] in ('building_train_1','building_train_2','building_train_4','building_train_7') and scenario.split('/')[1].startswith(('atlanta_','fairbanks_','phoenix_'))
 old=[json.loads(line) for line in (d/'native_trace.jsonl').open()];g8=a.repo/'Co_Kaggle/g8';data=g8/'competition_material/Data';sys.path[:0]=[str(a.repo),str(a.collector),str(data),str(g8/'rl/p24')]
 from Co_Kaggle.g8.rl.common import simulator as sim
 from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
 from energy_meter import SimulatorEnergy
 from collect import make_config,digest
 from smart_buildings.smart_control.utils import constants
 imports=data/'smart_buildings/smart_control/reward';prices={**literals(imports/'electricity_energy_cost.py'),**literals(imports/'natural_gas_energy_cost.py')}
 nb=g8/'submissions/submission-nb - Version 68.ipynb';assert sha(nb)==rec['notebook_sha256'];cfgsrc=data/'smart_buildings/training_scenarios'/scenario/'config.gin';source=make_config(cfgsrc,rec['actual_start'].replace('T',' ')[:16],rec['seed']);seed=rec['seed'];random.seed(seed);np.random.seed(seed);cls=sim.load_controller(68,path=nb)
 rows=[]
 with tempfile.TemporaryDirectory() as work,sim.simulator_working_directory(data):
  cfg=Path(work)/'config.gin';cfg.write_text(source);assert sha(cfg)==rec['config_sha256']
  env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.;spec=env.action_spec();policy=cls(create_building_meta_data(env,cfgsrc.parent),spec);record=[];native=env.get_reward_info_and_response
  def hook(*args,**kwargs):
   pair=native(*args,**kwargs)
   hws=env.building.simulator.hvac.hot_water_system; boiler=hws._heat_source
   # Read already-computed state values. Do not query mutating boiler sensor getter,
   # do not change simulation, and do not try to avoid metering via setpoint changes.
   tank=float(boiler._current_temperature);rt=float(boiler._return_water_temperature_sensor);flow=float(hws.total_flow_rate);temp_set=float(boiler._supply_water_temperature_setpoint)
   physical_reheat_W=constants.WATER_HEAT_CAPACITY*constants.WATER_DENSITY*flow*(tank-rt)
   record.append((pair,tank,rt,flow,temp_set,physical_reheat_W))
   return pair
  env.get_reward_info_and_response=hook;obs,_=env.reset();record.clear()
  for t,baseline in enumerate(old):
   act=sim.validate_action(policy.get_action(obs),spec);obs,rew,done,trunc,_=env.step(act);assert not (done or trunc) and len(record)==1
   pair,tank,rt,flow,temp_set,qheat=record.pop();info,r=pair
   assert digest(act)==baseline['action'] and digest(obs)==baseline['obs'],(a.case,t,'trajectory drift')
   meter=SimulatorEnergy();meter.update(info);m=meter.report();assert abs(m['electric_total']-baseline['parts']['electric_kwh'])<1e-8 and abs(m['gas_boiler']-baseline['parts']['gas_kwh'])<1e-8,(a.case,t,'meter drift')
   wt=price_coeffs(dt.datetime.fromisoformat(baseline['end'].replace('Z','+00:00'))-dt.timedelta(minutes=5),source,prices)
   rows.append({'t':t,'end':baseline['end'],'tank_K':tank,'return_water_K':rt,'water_flow_m3_s':flow,'water_setpoint_K':temp_set,'reheat_kwh':qheat/12000.,'meters':m,'loss':sum(baseline['parts'][k] for k in ('energy','carbon','comfort')),'weights':wt.tolist()})
  env.close()
 # Every quantity below is diagnostic. Overlap is not avoidable consumption;
 # distinct zones could require opposite service simultaneously.
 ch=np.array([r['meters']['chiller_ac'] for r in rows]);g=np.array([r['meters']['gas_boiler'] for r in rows]);pump=np.array([r['meters']['hydronic_pump'] for r in rows]);q=np.maximum(0.,np.array([r['reheat_kwh'] for r in rows]));flow=np.array([r['water_flow_m3_s'] for r in rows]);w=np.array([r['weights'] for r in rows]);loss=sum(r['loss'] for r in rows);co=(ch>1e-6)&(q>1e-6);nog=(flow<=1e-10)
 # Deliberately impossible idealization: eliminate opposing min(ch*COP,q) thermal
 # service and equivalent billed energy, or all no-flow gas and all pump. These are
 # screens for size, not actual achievable savings. Gas reduction capped at meter.
 opposing=np.minimum(3.5*ch,q);opp_loss=(w[:,0]*opposing/3.5+w[:,1]*np.minimum(opposing,g)).sum()
 report={'case':a.case,'scenario':scenario,'steps':len(rows),'all_archived_actions_observations_and_energy_meters_match':True,'notebook_sha256':sha(nb),'collector_receipt_sha256':sha(d/'receipt.json'),'archived_trace_sha256':sha(d/'native_trace.jsonl'),'meter_totals_kwh':{k:sum(r['meters'][k] for r in rows) for k in rows[0]['meters']},'positive_coil_heat_kwh':float(q.sum()),'simultaneous_chiller_reheat_ticks':int(co.sum()),'positive_coil_heat_during_chiller_kwh':float(q[co].sum()),'chiller_during_reheat_kwh':float(ch[co].sum()),'max_opposing_thermal_kwh':float(opposing.sum()),'idealized_opposing_fraction_of_loss':float(opp_loss/loss),'gas_without_flow_kwh':float(g[nog].sum()),'entire_no_flow_gas_fraction_of_loss':float((w[nog,1]*g[nog]).sum()/loss),'entire_shared_pump_fraction_of_loss':float((w[:,0]*pump).sum()/loss),'warning':'Not an achievable-savings estimate: opposing demand may involve different rooms; no-flow gas includes tank inventory and thermal losses; all pump electricity is needed when supplying heat. No metering manipulation or future observation is used by controller.','rows':rows}
 a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
