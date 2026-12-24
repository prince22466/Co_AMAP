"""Summarize same-anchor 2x2 warm-reallocation × tank-retention development arms.
Inputs are independent evaluator receipts; opening intervals are clock-based
6–10 AM cumulative-score differences, not individual actual-arrival maxima.
"""
import argparse,json,math,hashlib
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('v67','v68','equal3','hold','combined'):p.add_argument('--'+k,type=Path,required=True)
 a=p.parse_args();paths={k:getattr(a,k) for k in ('v67','v68','equal3','hold','combined')};data={k:json.loads(v.read_text()) for k,v in paths.items()};b=data['v68'];assert b['steps']==1152
 for k,v in data.items():
  for key in ('scenario','date','seed','steps','config_sha','occ','start_inventory'):assert v[key]==b[key],(k,key)
  assert all(t['t']==12*(i+1) for i,t in enumerate(v['hours'])),k
 # This anchor has exact V67/V68 action/reward equality. Not a universal claim.
 assert data['v67']['action_sha']==b['action_sha'] and data['v67']['parts_sum']==b['parts_sum']
 def tbl(r):
  return {x['t']:x for x in r['hours']}
 def row(r,s,t):
  d=tbl(r)
  def get(i,key,sub=None):
   if i==0:return 0.
   return d[i][key] if not sub else d[i][sub].get(key,0.)
  def delta(k,sub=None):return get(t,k,sub)-get(s,k,sub)
  return {'t0':s,'t1':t,'mean_loss':delta('total')/(t-s),**{k:delta(k)/(t-s) for k in ('energy','carbon','comfort')},'raw_kwh':{k:delta(k,'meters') for k in ('gas_boiler','electric_total')},'occupied_room_steps':{k:delta(k,'rooms') for k in ('occupied','cold','hot')}}
 def report(r):
  return {'notebook_sha':r['notebook_sha'],'actions_sha':r['action_sha'],'relative_loss_fraction':r['loss_mean']/b['loss_mean']-1,'loss_mean':r['loss_mean'],'weighted_terms_mean':{k:v/r['steps'] for k,v in r['parts_sum'].items()},'raw_meters':r['meters'],'occupied_room_safety':r['rooms'],'end_inventory':r['end_inventory'],'end_inventory_delta_vs_baseline_kwh':{k:r['end_inventory'][k]-b['end_inventory'][k] for k in ('cvs','interior_mass','tank')},'hold_steps':r.get('tank_hold_steps'),'gas_without_flow_kwh':r.get('gas_no_flow_kwh'),'each_day':[row(r,i,i+288) for i in range(0,1152,288)],'each_06_to_10_clock_interval':[row(r,i,i+48) for i in range(0,1152,288)],'every_day_after_10_to_next_opening':[row(r,i+48,i+288) for i in range(0,1152,288)]}
 L={k:v['loss_mean'] for k,v in data.items()}
 # Negative linear interaction implies combined improvement exceeds the
 # arithmetic sum of the independent arm improvements (on this one anchor).
 result={'scope':'development only, one 96-hour anchor. Opening clock windows, not actual first-arrival worst-tail windows. Global worst occupied cold/hot provided separately.','inputs_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},'scenario':b['scenario'],'seed':b['seed'],'date':b['date'],'config_sha':b['config_sha'],'all_occ_time_and_initial_inventory_match':True,'v67_v68_exact_action_and_reward_parity':True,'arms':{k:report(v) for k,v in data.items()},'factorial_mean_loss_effects':{'equal3_only':L['equal3']-L['v68'],'hold_only':L['hold']-L['v68'],'interaction':L['combined']-L['hold']-L['equal3']+L['v68'],'combined':L['combined']-L['v68']}}
 print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
