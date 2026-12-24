"""Reopened Denver5 prefix comparison against immutable V68/V70 archives.
Reconstruct gas/electric kWh from the two independent official weighted
energy/carbon equations; verify on revised arm against direct raw meters.
No reconstructed quantity is an input to any controller.
"""
import argparse,ast,csv,datetime as dt,gzip,hashlib,json,re
from pathlib import Path
import numpy as np
import holidays

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lits(path):return {x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse(path.read_text()).body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and isinstance(x.value,ast.Tuple)}
def archive(p,n):
 with gzip.open(p/'trace.csv.gz','rt') as f:return list(csv.DictReader(f))[:n]
def physical(p,n):return [json.loads(l) for i,l in enumerate((p/'rows.jsonl').open()) if i<n]

def coefficients(repo):
 root=repo/'Co_Kaggle/g8/competition_material/Data/smart_buildings';cfg=root/'training_scenarios/building_train_5/denver_3/config.gin';s=cfg.read_text();rew=root/'smart_control/reward';prices=lits(rew/'electricity_energy_cost.py')|lits(rew/'natural_gas_energy_cost.py')
 em=float(re.search(r'^max_electricity_rate\s*=\s*([0-9.]+)',s,re.M).group(1))/1000.;gm=float(re.search(r'^max_natural_gas_rate\s*=\s*([0-9.]+)',s,re.M).group(1))/1000.;us=holidays.US()
 def matrix(end):
  t=dt.datetime.fromisoformat(end.replace('Z','+00:00'))-dt.timedelta(minutes=5)
  pe=prices['WEEKDAY_PRICE_BY_HOUR' if t.weekday()<5 and t.date() not in us else 'WEEKEND_PRICE_BY_HOUR'][t.hour]/100.;pg=prices['GAS_PRICE_BY_MONTH_SOURCE'][t.month-1]/293.07107
  ce=prices['CARBON_EMISSION_BY_HOUR'][t.hour]/1000.;cg=53.12/293.07107
  return 12.*.2*np.asarray([[pe/(em*pe+gm*pg),pg/(em*pe+gm*pg)],[ce/(em*ce+gm*cg),cg/(em*ce+gm*cg)]])
 return matrix

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--archive68',type=Path,required=True);p.add_argument('--archive70',type=Path,required=True);p.add_argument('--phys68',type=Path,required=True);p.add_argument('--phys70',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);a=p.parse_args();cr=json.loads((a.candidate/'receipt.json').read_text());n=int(cr['steps']);assert cr['scenario']=='building_train_5/denver_3';r=physical(a.candidate,n);base=archive(a.archive68,n);hold=archive(a.archive70,n);bphys=physical(a.phys68,n);hphys=physical(a.phys70,n);assert len(r)==len(base)==len(hold)==len(bphys)==len(hphys)==n
 matrix=coefficients(a.repo);actual=np.array([[float(x['parts'][k]) for k in ('energy','carbon','comfort')] for x in r]);B=np.array([[float(x[k]) for k in ('energy','carbon','comfort')] for x in base]);H=np.array([[float(x[k]) for k in ('energy','carbon','comfort')] for x in hold]);mats=np.asarray([matrix(x['end']) for x in r]);
 for i in range(n):assert r[i]['end']==base[i]['utc_end']==hold[i]['utc_end']==bphys[i]['end']==hphys[i]['end'] and r[i]['occupancy']['rooms']==int(base[i]['occupied_rooms'])==int(hold[i]['occupied_rooms'])
 def report(name,parts,rows,physicalrows):
  meter=np.linalg.solve(mats,parts[:,:2,None])[:,:,0];assert np.min(meter)>-1e-6,(name,np.min(meter));meter=np.maximum(0.,meter)
  pks={}
  for maskname,mask in [('all',np.ones(n,bool)),('opening',np.array([int(x['opening_hour']) for x in base],bool))]:
   v=[x for i,x in enumerate(rows) if mask[i]]; pks[maskname]=dict(cold=sum(int(x['cold']) for x in v),hot=sum(int(x['hot']) for x in v),worst_cold_K=max(float(x['worst_cold_K']) for x in v),worst_hot_K=max(float(x['worst_hot_K']) for x in v))
  return {'loss':float(parts.sum()/n),'weighted_terms':dict(zip(('energy','carbon','comfort'),parts.mean(axis=0).tolist())),'reconstructed_raw_electric_kwh':float(meter[:,0].sum()),'reconstructed_raw_gas_kwh':float(meter[:,1].sum()),'safety':pks,'terminal_tank_K':physicalrows[-1]['tank_after_K'],'hold_steps':physicalrows[-1]['actor_hold_steps']}
 ans={'steps':n,'scope':'Same reopened stock case prefix only. Reconstructed meters are linear official E/C equations; no full month claim.','arm':{'v68':report('v68',B,base,bphys),'v70':report('v70',H,hold,hphys),'revised':report('revised',actual,[x['occupancy'] for x in r],r)},'candidate_receipt_sha256':sha(a.candidate/'receipt.json')}
 for key,col in [('electric_total','reconstructed_raw_electric_kwh'),('gas_boiler','reconstructed_raw_gas_kwh')]:
  error=abs(cr['raw_meter'][key]-ans['arm']['revised'][col]);assert error<max(1e-5,1e-6*cr['raw_meter'][key]),(key,error)
 ans['all_target_room_occupancy_records_match']=all(bphys[i]['actual_room'][z]['n']==hphys[i]['actual_room'][z]['n']==r[i]['actual_room'][z]['n'] for i in range(n) for z in ('room_58','room_70'))
 frames={}
 for t in (658,852,863,864,867,868,978,981,1011):
  if t>=n:continue
  q={}
  for key,rows in [('v68',bphys),('v70',hphys),('revised',r)]:
   x=rows[t];q[key]={'tank_before_K':x['tank_before_K'],'tank_after_K':x['tank_after_K'],'reference_tank_K':x.get('reference_tank_K'),'water_flow_m3_s':x['actual_total_water_flow_m3_s'],'hold_steps':x['actor_hold_steps'],'service_compensated_steps':x.get('service_compensated_steps'),'actual_room':x['actual_room']}
   if 'all_room_temps' in x and 'all_room_temps' in bphys[t]:q[key]['max_abs_room_temp_diff_vs_v68_K']=max(abs(v-bphys[t]['all_room_temps'][z]) for z,v in x['all_room_temps'].items())
  frames[str(t)]=q
 ans['causal_frames']=frames;ans['candidate_counters']={k:cr[k] for k in ('first_action_difference','tank_hold_steps','service_compensated_steps','service_max_reference_gap_K','service_max_coil_error_kw')}
 print(json.dumps(ans,indent=2,allow_nan=False))
if __name__=='__main__':main()
