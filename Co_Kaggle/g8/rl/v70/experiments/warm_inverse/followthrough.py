"""Summarize terminal carry and intervening openings, not just endpoint reward."""
from pathlib import Path
import json
w=Path(__file__).parent
def read(n):
 return json.loads((w/f'runs/a1audit-{n}-1152/receipt.json').read_text())
def main():
 b,v=read('v68'),read('equal2');assert b['occ']==v['occ'] and b['config_sha']==v['config_sha']
 hours=lambda d: {q['t']:q for q in d['hours']}
 ha,hb=hours(b),hours(v)
 def delta(x,a,z,k,sub=None):
  one=lambda t:0 if t==0 else x[t][k] if not sub else x[t][sub].get(k,0)
  return one(z)-one(a)
 def row(a,z):
  result=dict(start_step=a,end_step=z)
  for k in ('total','comfort','energy','carbon'):
   old,new=(delta(s,a,z,k) for s in (ha,hb));result[k]=dict(v68=old,candidate=new,improvement_pct=(100*(1-new/old) if old else None))
  result['occupied_roomstep_delta']={k:delta(hb,a,z,k,'rooms')-delta(ha,a,z,k,'rooms') for k in ('cold','hot','occupied')}
  result['raw_kwh_delta']={k:delta(hb,a,z,k,'meters')-delta(ha,a,z,k,'meters') for k in ('gas_boiler','chiller_ac','fan','hydronic_pump','electric_total')}
  return result
 z=1152;summary=dict(full=row(0,z),days=[row(i,i+288) for i in range(0,z,288)],opening_6_to_10_local=[row(i,i+48) for i in range(0,z,288)],worst_occupied_measurements=[v['rooms'] for v in (b,v)],
   real_audit=v['physical_audit'],terminal_inventory_delta_kwh={k:v['end_inventory'][k]-b['end_inventory'][k] for k in ('cvs','interior_mass','tank')},initial_inventory_identical=b['start_inventory']==v['start_inventory'],
   terminal_tank_K=[s['hours'][-1].get('tank_K') for s in [b,v]],terminal_water_command_K=[s['hours'][-1].get('water_command_K') for s in [b,v]],
   note='UTC/local labels use simulator clock; opening interval [06:00,10:00), by clock rather than actual first individual arrival.')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
