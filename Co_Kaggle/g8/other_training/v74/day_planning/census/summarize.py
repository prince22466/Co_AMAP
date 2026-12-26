"""Combine nine case aggregates and strict parity receipts without raw rows."""
from collections import Counter,defaultdict
from pathlib import Path
import json,argparse
p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',type=Path);p.add_argument('--openings',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
data=sorted((json.loads(x.read_text()) for x in a.cases),key=lambda j:j['case']);means=lambda c,d:100*c/d if d else None
assert len(data)==9 and len(set(d['case'] for d in data))==9 and all(d['complete_steps']==2592 and d['archive_metrics_identical'] for d in data)
fuel=['gas','compressor','fan','pump','ashp']
allv=Counter(); multi={};sh=Counter();op=defaultdict(Counter)
for d in data:
    allv.update(d['all']);sh.update(d['shift_only_optimistic_upper_bound_score_sums'])
    for k in ('by_building_phase','by_room_phase','by_occupied_room_share','by_price_usd_kWh','by_tariff_hour'):
        for label,row in d[k].items():multi.setdefault(k,{}).setdefault(label,Counter()).update(row)
for v in json.loads(a.openings.read_text()).values():
    for k,row in v.items():op[k].update(row)
n=allv['steps']; L=sum(allv[k] for k in ('energy','carbon','comfort'))
def short(d):
    t=d['all'];N=d['complete_steps'];z=sum(t[k] for k in ['comfort','energy','carbon'])
    fuel_rows={k:{'kWh':t['kWh_'+k], 'energy_and_carbon_pct_of_case_loss':means(t['energy_'+k]+t['carbon_'+k],z)} for k in fuel}
    return {'loss':z/N,'comfort_pct_of_case_loss':means(t['comfort'],z),'energy_pct_of_case_loss':means(t['energy'],z),'carbon_pct_of_case_loss':means(t['carbon'],z),'fuel':fuel_rows,'action_sha256':d['archive_action_sha256'],'observation_sha256':d['archive_observation_sha256'],'reward_sha256':d['archive_reward_sha256']}
def grouped(x):
    return {k:{'steps':row['steps'],'energy_pct_of_panel_loss':means(row['energy'],L),'carbon_pct_of_panel_loss':means(row['carbon'],L),'comfort_pct_of_panel_loss':means(row['comfort'],L),'raw_kWh':{k2:row['kWh_'+k2] for k2 in fuel},'electricity_bill_carbon_pct_of_panel_loss':means(sum(row['energy_'+k2]+row['carbon_'+k2] for k2 in fuel if k2!='gas'),L),'gas_bill_carbon_pct_of_panel_loss':means(row['energy_gas']+row['carbon_gas'],L)}
    for k,row in x.items()}
room=multi['by_room_phase'];total_q=sum(r['reheat_kWh_th'] for r in room.values()); total_flow=sum(r['flow_m3'] for r in room.values())
for k in ('by_building_phase','by_occupied_room_share','by_price_usd_kWh','by_tariff_hour'):
    for j in ('comfort','energy','carbon'):
        assert abs(sum(d[j] for d in multi[k].values())-allv[j])<1e-8
assert abs(sum(d['comfort'] for d in room.values())-allv['comfort'])<1e-8
assert abs(sum(d['comfort'] for d in room.values())-sum(op[k]['cold_loss_sum']+op[k]['hot_loss_sum'] for k in ('opening_hour','outside_opening_hour')))<1e-5
fuel_rows={k:{'kWh':allv['kWh_'+k], 'energy_pct_of_panel_loss':means(allv['energy_'+k],L),'carbon_pct_of_panel_loss':means(allv['carbon_'+k],L),'energy_and_carbon_pct_of_panel_loss':means(allv['energy_'+k]+allv['carbon_'+k],L)} for k in fuel}
o={'scope':'Nine known FIT buildings, nine consecutive days each; conditioned estimates/bounds under current controller, not a held-out score, not a plan benefit or a room-wise fuel credit. Before/after phases describe only observed occupancy within each calendar date.',
'panel':{'known_fit_cases':len(data),'decisions':int(n),'baseline_mean_loss':L/n,'weighted_components':{k:allv[k]/n for k in ('comfort','energy','carbon')},'component_pct_of_panel_loss':{k:means(allv[k],L) for k in ('comfort','energy','carbon')},'fuel':fuel_rows,'reference_percent_for_target':10},
'limit_fixed_daily_fuel_energy_and_carbon_pct_of_panel_loss':{k:means(v,L) for k,v in sh.items()},'by_case':{d['case']:short(d) for d in data},'measured_room_service':{k:{**row,'percent_of_coil_heat':means(row['reheat_kWh_th'],total_q),'percent_of_airflow':means(row['flow_m3'],total_flow),'comfort_pct_of_panel_loss':means(row['comfort'],L)} for k,row in room.items()},
'opening':{k:{**v,'pool_pct_of_all_comfort':means(v['cold_loss_sum']+v['hot_loss_sum'],allv['comfort']),'pool_pct_of_panel_loss':means(v['cold_loss_sum']+v['hot_loss_sum'],L),'single_room_active_loss_as_pct_of_panel_loss':means(v['single_room_active_loss_sum'],L)} for k,v in op.items()},'by_phase':grouped(multi['by_building_phase']),'by_occupied_room_fraction':grouped(multi['by_occupied_room_share']),'by_price':grouped(multi['by_price_usd_kWh']),'by_tariff_UTC_hour':grouped(multi['by_tariff_hour'])}
a.out.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n')
