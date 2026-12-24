"""Frozen isolated tank-retention experiment vs an exact archived V68 trace.
Runs one single-worker stock-physics episode, same generated config/time/seed,
recording all actual scorer terms, raw meters and occupied-room tails. No
simulator-only diagnostic state reaches controller. Reports trajectory and
occupancy parity, opening-specific measures, and terminal tank inventory.
"""
import argparse, datetime as dt, hashlib, json, os, random, struct, sys, tempfile
from pathlib import Path
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[x]='1'
import numpy as np
from audit import literals,price_coeffs,sha

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--collector',type=Path,required=True);p.add_argument('--case',choices=['vf11'],required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--notebook',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--baseline-meters',type=Path);a=p.parse_args()
 d=a.archive/a.case; rec=json.loads((d/'receipt.json').read_text()); scenario=rec['scenario'];assert scenario == 'building_train_1/fairbanks_1'
 old=[json.loads(line) for line in (d/'native_trace.jsonl').open()];g8=a.repo/'Co_Kaggle/g8';data=g8/'competition_material/Data';sys.path[:0]=[str(a.repo),str(a.collector),str(data),str(g8/'rl/p24')]
 from Co_Kaggle.g8.rl.common import simulator as sim
 from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
 from energy_meter import SimulatorEnergy
 from collect import make_config,digest
 imports=data/'smart_buildings/smart_control/reward';prices={**literals(imports/'electricity_energy_cost.py'),**literals(imports/'natural_gas_energy_cost.py')}
 nb=a.notebook;assert sha(nb)=='1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce';cfgsrc=data/'smart_buildings/training_scenarios'/scenario/'config.gin';source=make_config(cfgsrc,rec['actual_start'].replace('T',' ')[:16],rec['seed']);seed=rec['seed'];random.seed(seed);np.random.seed(seed);cls=sim.load_controller(68,path=nb);nbhash=sha(nb)
 rows=[];first_diff=None;meter=SimulatorEnergy();tot=np.zeros(3);rooms={}
 with tempfile.TemporaryDirectory() as work,sim.simulator_working_directory(data):
  cfg=Path(work)/'config.gin';cfg.write_text(source);assert sha(cfg)==rec['config_sha256']
  env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.;spec=env.action_spec();policy=cls(create_building_meta_data(env,cfgsrc.parent),spec);record=[];native=env.get_reward_info_and_response
  def hook(*args,**kwargs):
   pair=native(*args,**kwargs);hws=env.building.simulator.hvac.hot_water_system;boiler=hws._heat_source
   record.append((pair,float(boiler._current_temperature),float(hws.total_flow_rate),float(boiler._supply_water_temperature_setpoint)))
   return pair
  env.get_reward_info_and_response=hook;obs,_=env.reset();record.clear()
  for t,baseline in enumerate(old):
   prev_hold=getattr(policy.actor,'tank_hold_steps',0);act=sim.validate_action(policy.get_action(obs),spec);changed_hold=getattr(policy.actor,'tank_hold_steps',0)>prev_hold
   obs,rew,done,trunc,_=env.step(act);assert not (done or trunc) and len(record)==1
   pair,tank,flow,setpoint=record.pop();info,r=pair
   if digest(act)!=baseline['action'] and first_diff is None:first_diff=t
   assert info.end_timestamp.ToJsonString()==baseline['end']
   occ=hashlib.sha256();occupied=cold=hot=0;worst_cold=worst_hot=0.
   zone_data={}
   for name,z in sorted(info.zone_reward_infos.items()):
    n=float(z.average_occupancy);occ.update(name.encode()+b'\0'+struct.pack('!d',n))
    if n<=0:continue
    occupied+=1;low=float(z.heating_setpoint_temperature);hi=float(z.cooling_setpoint_temperature);T=float(z.zone_air_temperature);c=max(0.,low-T);h=max(0.,T-hi);cold+=int(c>0);hot+=int(h>0);worst_cold=max(worst_cold,c);worst_hot=max(worst_hot,h);v=rooms.setdefault(name,[0,0,0,0.,0.]);v[0]+=1;v[1]+=int(c>0);v[2]+=int(h>0);v[3]=max(v[3],c);v[4]=max(v[4],h);zone_data[name]=[n,T,low,hi]
   assert occ.hexdigest()==baseline['occ_hash'],(a.case,t,'occupancy drift')
   m=SimulatorEnergy();m.update(info);meters=m.report();meter.update(info)
   part=sim.weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights);assert abs(sum(part.values())+rew)<1e-8
   tot+=np.array([part[k] for k in ('energy','carbon','comfort')]);rows.append({'t':t,'end':baseline['end'],'tank_K':tank,'water_flow_m3_s':flow,'water_setpoint_K':setpoint,'holding':changed_hold,'meters':meters,'parts':part,'occupied':occupied,'cold':cold,'hot':hot,'extreme_K':[worst_cold,worst_hot]})
  env.close()
 assert sha(nb)==nbhash
 def metrics(rows,baseline=False):
  def get(row,k):return row['parts'][k]
  out={k:sum(get(r,k) for r in rows)/len(rows) for k in ('energy','carbon','comfort')};out['loss']=sum(out.values());out['cold']=sum(r['parts']['cold'] if baseline else r['cold'] for r in rows);out['hot']=sum(r['parts']['hot'] if baseline else r['hot'] for r in rows);out['worst_cold_K']=max(r['extreme_K'][0] for r in rows);out['worst_hot_K']=max(r['extreme_K'][1] for r in rows);out['occupied']=sum(r['occupied'] for r in rows);out['raw_gas_kwh']=sum(r['parts']['gas_kwh'] if baseline else r['meters']['gas_boiler'] for r in rows);out['raw_electric_kwh']=sum(r['parts']['electric_kwh'] if baseline else r['meters']['electric_total'] for r in rows);return out
 base=metrics(old,True);candidate=metrics(rows);start=next((i for i in range(12,len(rows)) if rows[i]['occupied'] and all(not x['occupied'] for x in rows[i-12:i])),None)
 bmet=None if a.baseline_meters is None else json.loads(a.baseline_meters.read_text());inventory=None
 if bmet:
  assert bmet['case']==a.case and bmet['all_archived_actions_observations_and_energy_meters_match'];assert len(bmet['rows'])==len(rows)
  btemp=bmet['rows'][-1]['tank_K'];ctemp=rows[-1]['tank_K'];delta=ctemp-btemp;deficit=max(0.,-delta)*1.5*1000.*4180./3.6e6;w=price_coeffs(dt.datetime.fromisoformat(rows[-1]['end'].replace('Z','+00:00'))-dt.timedelta(minutes=5),source,prices)[1];inventory={'baseline_end_tank_K':btemp,'candidate_end_tank_K':ctemp,'delta_storage_kwh':delta*1.5*1000.*4180./3.6e6,'candidate_no_inventory_credit_loss':candidate['loss']+deficit*w/len(rows),'candidate_gas_without_flow_kwh':sum(r['meters']['gas_boiler'] for r in rows if r['water_flow_m3_s']<=1e-10),'baseline_gas_without_flow_kwh':bmet['gas_without_flow_kwh']}
 report={'case':a.case,'scenario':scenario,'steps':len(rows),'candidate_sha256':nbhash,'base_archive_sha256':sha(d/'native_trace.jsonl'),'baseline':base,'candidate':candidate,'delta_loss_fraction':candidate['loss']/base['loss']-1,'all_occupancy_and_time_hashes_match':True,'first_action_change':first_diff,'hold_steps':sum(r['holding'] for r in rows),'following_opening_start':start,'opening_hour_baseline':metrics(old[start:start+12],True) if start is not None else None,'opening_hour_candidate':metrics(rows[start:start+12]) if start is not None else None,'tank_inventory_check':inventory,'meter_totals':meter.report(),'per_room_candidate':rooms,'rows':rows}
 a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('rows','per_room_candidate')},indent=2))
if __name__=='__main__':main()
