"""Read-only C6 development diagnostics; not a deployed policy or score test.

Usage: python audit.py --archive /path/to/c6/train --repo /path/to/Co_AMAP
Uses only eight enumerated historical train cases. All same-service tests are optimistic
nominal thermal models (averaged native corners, 350 K tank, no pump/rebound).
"""
import argparse, ast, hashlib, json, math, re, datetime as dt
from pathlib import Path
import numpy as np
CASES=('vf11','vf22','vf77','va12','va45','vp26','vp48','vp73')
CP=1.2*1.006; A=CP*2*math.sqrt(.1); W=1000*4.18*.108*math.sqrt(20)/3600; TD=308.15

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def literals(path):
 return {x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse(path.read_text()).body
         if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and isinstance(x.value,ast.Tuple)}

def price_coeffs(ts,cfg,prices):
 pe=prices['WEEKDAY_PRICE_BY_HOUR' if ts.weekday()<5 else 'WEEKEND_PRICE_BY_HOUR'][ts.hour]/100
 ce=prices['CARBON_EMISSION_BY_HOUR'][ts.hour]/1000
 pg=prices['GAS_PRICE_BY_MONTH_SOURCE'][ts.month-1]/293.07107; cg=53.12/293.07107
 em=float(re.search(r'^max_electricity_rate\s*=\s*([0-9.]+)',cfg,re.M).group(1))/1000
 gm=float(re.search(r'^max_natural_gas_rate\s*=\s*([0-9.]+)',cfg,re.M).group(1))/1000
 # Official weighted loss per kWh, dt=1/12 h. No shifting policy uses oracle rates.
 return 12*np.array([.2*pe/(em*pe+gm*pg)+.2*ce/(em*ce+gm*cg),
                     .2*pg/(em*pe+gm*pg)+.2*cg/(em*ce+gm*cg)])

def columns(row, prefix): return dict(zip(row[prefix+'_feature_names'],np.array(row[prefix+'_features']).T))
def ratio(n,d):return n/d if d else 0.

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);a=p.parse_args()
 data=a.repo/'Co_Kaggle/g8/competition_material/Data'; reward=data/'smart_buildings/smart_control/reward';prices={**literals(reward/'electricity_energy_cost.py'),**literals(reward/'natural_gas_energy_cost.py')}
 output={}
 for case in CASES:
  d=a.archive/case; receipt=json.loads((d/'receipt.json').read_text());scenario=receipt['scenario'];assert scenario.split('/')[0] in ('building_train_1','building_train_2','building_train_4','building_train_7') and scenario.split('/')[1].startswith(('atlanta_','fairbanks_','phoenix_'))
  cfgpath=data/'smart_buildings/training_scenarios'/scenario/'config.gin';cfg=cfgpath.read_text();trace=[json.loads(line) for line in (d/'native_trace.jsonl').open()];
  kwh=np.array([[r['parts']['electric_kwh'],r['parts']['gas_kwh']] for r in trace]);wt=np.array([price_coeffs(dt.datetime.fromisoformat(r['end'].replace('Z','+00:00'))-dt.timedelta(minutes=5),cfg,prices) for r in trace]);
  ec=np.array([r['parts']['energy']+r['parts']['carbon'] for r in trace]);tot=ec+np.array([r['parts']['comfort'] for r in trace]);
  assert abs((kwh*wt).sum()-ec.sum())<max(1e-8,1e-6*ec.sum()),case
  timing={'steps':len(trace),'weighted_loss_sum':float(tot.sum()),'cost_carbon_reconstruction_relative_error':float(abs((kwh*wt).sum()/ec.sum()-1)),'fixed_quantity_ideal_timing_upper_bound_fraction':float((ec.sum()-(wt.min(axis=0)*kwh.sum(axis=0)).sum())/tot.sum())}
  total=np.zeros(4); qualifying=0; warm={}; heat=np.zeros(8); warm_census=np.zeros(4); gasvent=np.zeros(2);
  # tick -> model chiller electric, reheat thermal, pump, fan; factual normal menus only.
  ticks={}; seen=set()
  for line in (d/'factual.jsonl').open():
   row=json.loads(line)
   if row['role']!='native': continue
   key=(row['tick'],row['ahu']);assert key not in seen;seen.add(key)
   c=columns(row,'candidate');f=columns(row,'focal_zone')
   if not c['run']:continue
   # next temperature and delivered net heat for neutral average of two modeled corners.
   T=(f['next_K_c0']+f['next_K_c1'])/2;q=(f['net_heat_kw_c0']+f['net_heat_kw_c1'])/2;C=f['candidate_air'];r0=float(c['recirc']);p0=float(c['peak']);ret=float(c['return_K']);O=float(c['outside_K']);S0=float(c['sat_K']);wg=float(c['w_gas0']);we=float(c['w_elec0']);
   ch=float((c['chill_kw_c0']+c['chill_kw_c1'])/2);g=float((c['heat_kw_c0']+c['heat_kw_c1'])/2);pump=float((c['pump_kw_c0']+c['pump_kw_c1'])/2);fan=float((c['fan_kw_c0']+c['fan_kw_c1'])/2)
   k=ticks.setdefault(row['tick'],np.zeros(6));k[:4]+=ch,g,pump,fan;k[4]+=int(ch>1e-6 and g>1e-6);k[5]+=min(ch*3.5,g)
   warm_census+=ch,ch*(S0<=285+1e-6),ch*(p0<=1+1e-6),ch*(O<ret)
   mix0=r0*ret+(1-r0)*O;S0_actual=min(S0,mix0)
   gasvent+=max(0.,ret-mix0)*np.sum(C),g
   if row['load']=='heat-only':
    minQ=np.maximum(0.,q/np.maximum(1e-8,TD-T)); neg=np.maximum(0.,-q/np.maximum(1e-8,T-S0_actual)); lower=np.maximum.reduce([minQ,neg,np.full_like(C,.1*A)])
    heat+=np.sum(C),np.sum(np.maximum(0.,C-minQ)),np.sum(np.maximum(0.,C-lower)),np.sum(C[(C<=A*p0*.1+1e-6)&(q<=0)]),g,we*0+wg*g,np.sum(np.maximum(0.,C-minQ))*max(0.,ret-mix0),1
   # Nominal fixed-zone-Q and no reduction of any zone's outdoor airflow.
   def cost(C,p,S,mix,r):
    rh=np.maximum(0.,q-C*(S-T));return float(wg*rh.sum()+we*C.sum()*(max(0.,mix-S)/3.5+200*p*p*(2-r)/(1000*.9*CP)))
   base=cost(C,p0,S0_actual,mix0,r0);best=base
   for r in sorted(set((0,.175,.35,.525,.7,r0))):
    mix=r*ret+(1-r)*O
    for target in sorted(set((*range(285,306),S0))):
     S=min(target,mix);dT=T-S;coil=W*max(0.,350-S)
     lo=np.maximum(0.,q/np.maximum(1e-8,TD-T));hi=np.full_like(lo,np.inf)
     pos=dT>1e-8;neg=dT<-1e-8;zero=~(pos|neg)
     if np.any(zero & ((q<0)|(q>coil))):continue
     lo[pos]=np.maximum(lo[pos],-q[pos]/dT[pos]);hi[pos]=(coil-q[pos])/dT[pos]
     hi[neg]=q[neg]/(-dT[neg]);lo[neg]=np.maximum(lo[neg],(q[neg]-coil)/(-dT[neg]));lo=np.maximum(lo,C*(1-r0)/(1-r));
     peak=max(1.,lo.max()/A);newC=np.maximum(lo,peak*A*.1)
     if peak>1.6+1e-8 or np.any(newC>hi+1e-8) or np.any(newC>peak*A+1e-8) or newC.sum()>18.5*CP+1e-8 or np.any(q>newC*(TD-T)+1e-8):continue
     best=min(best,cost(newC,peak,S,mix,r))
   total+=[base,best,base-best,1];b=warm.setdefault(row['load'],np.zeros(4));b+=[base,best,base-best,1]
  # Proxy overlap not actual device power; actual meter totals by overlap classification
  # are only a generous upper exposure and do not establish cancelable thermal demand.
  cs=np.array(list(ticks.values()));overlap={'normal_running_menu_building_ticks':len(cs),'normal_menu_cooling_reheat_same_ahu_ticks':int((cs[:,4]>0).sum()),'normal_menu_building_cooling_reheat_ticks':int(((cs[:,0]>1e-6)&(cs[:,1]>1e-6)).sum()),'same_ahu_reheat_cancel_proxy_thermal_kwh':float(cs[:,5].sum()/12),'total_normal_menu_reheat_proxy_thermal_kwh':float(cs[:,1].sum()/12),'total_normal_menu_chiller_proxy_electric_kwh':float(cs[:,0].sum()/12),'total_normal_menu_pump_proxy_electric_kwh':float(cs[:,2].sum()/12)}
  overlap['cancel_proxy_fraction_of_normal_reheat']=ratio(cs[:,5].sum(),cs[:,1].sum())
  output[case]={'scenario':scenario,'actual_start':receipt['actual_start'],'seed':receipt['seed'],'input_sha256':{k:sha(d/k) for k in ('factual.jsonl','native_trace.jsonl','receipt.json')}|{'stock_config.gin':sha(cfgpath)},'notebook_sha256':receipt['notebook_sha256'],'collector_config_sha256':receipt['config_sha256'],'timing_bound':timing,'normal_running_menus':int(total[3]),'same_service_screen':{'old_equipment_proxy':float(total[0]),'new_equipment_proxy':float(total[1]),'proxy_saving_fraction':ratio(total[2],total[0]),'by_load':{k:{'menus':int(v[3]),'proxy_saving_fraction':ratio(v[2],v[0])} for k,v in warm.items()}},'heat_only_airflow_screen':{'menus':int(heat[-1]),'ignoring_floors_and_cooling_headroom_fraction':ratio(heat[1],heat[0]),'including_min_running_floor_and_same_signed_Q_headroom_fraction':ratio(heat[2],heat[0]),'floor_and_nonpositive_Q_share':ratio(heat[3],heat[0]),'ideal_q_only_outdoor_air_thermal_overhead_fraction_of_reheat_proxy':ratio(heat[6],heat[4])},'cooling_proxy':{'at_min_SAT_fraction':ratio(warm_census[1],warm_census[0]),'at_min_pressure_fraction':ratio(warm_census[2],warm_census[0]),'outside_cooler_than_return_fraction':ratio(warm_census[3],warm_census[0])},'outdoor_sensible_cooling_as_fraction_of_reheat_proxy_all_running_modes':ratio(gasvent[0],gasvent[1]),'simultaneous_conditioning_proxy':overlap}
 print(json.dumps(output,indent=2,allow_nan=False))
if __name__=='__main__':main()
