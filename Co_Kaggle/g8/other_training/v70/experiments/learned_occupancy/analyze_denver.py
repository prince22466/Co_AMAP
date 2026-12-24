"""Reconcile exact archived replay and diagnostic guard prefix."""
import argparse, datetime, hashlib, json,math
from pathlib import Path
KEYS=('energy','carbon','comfort')
def load(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.open()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('native68',type=Path);p.add_argument('native70',type=Path);p.add_argument('--candidate',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 paths={'v68':a.native68,'v70':a.native70}
 if a.candidate:paths['candidate']=a.candidate
 allrows={k:rows(v/'rows.jsonl') for k,v in paths.items()};receipts={k:load(v/'receipt.json') for k,v in paths.items()};base=allrows['v68'];ref=allrows['v70'];assert len(base)==len(ref)==1160
 for k,rr in allrows.items():
  assert len(rr)==1160 and receipts[k]['steps']==1160 and receipts[k]['scenario']=='building_train_5/denver_3'
  assert receipts[k]['exact_actions_and_native_weighted_rewards']==(k!='candidate')
  for i,(r,b) in enumerate(zip(rr,base)):
   assert r['step']==i and r['end']==b['end'] and r['occ_hash']==b['occ_hash'] and r['occupied']==b['occupied']
   assert math.isclose(sum(r['parts'][k] for k in KEYS),r['loss'],abs_tol=1e-8,rel_tol=1e-7)
 def details(row,room='room_70'):
  d=row['actual_room'][room];t=row['targets'].get(room,{})
  return {'t':row['step'],'end':row['end'],'actual_K':d['K'],'actual_occupancy':d['n'],'actual_low':d['lo'],'actual_high':d['hi'],'target':t,'tank_K':row['tank_before_K'],'hold_steps':row['actor_hold_steps']}
 def floor_guard_evidence(rr):
  out=[]
  prev=None
  for i,x in enumerate(rr):
   t=x['targets'].get('room_70',{});c=t.get('departure_counts');n=x['actual_room']['room_70']['n'];state=(c,t.get('is_inferred_vacant'),n)
   if i>=863 and i<=1017 and state!=prev:out.append(details(x))
   prev=state
  return out
 def metrics(k,rr,segment):
  seq=rr[segment];N=len(seq); assert N>0
  z={x:math.fsum(r['parts'][x] for r in seq)/N for x in KEYS}
  z.update(loss=sum(z.values()),cold=sum(r['cold'] for r in seq),hot=sum(r['hot'] for r in seq),worst_cold_K=max(r['extreme_K'][0] for r in seq),worst_hot_K=max(r['extreme_K'][1] for r in seq),occupied_room_steps=sum(r['occupied'] for r in seq))
  temp=z['room70_peak_hot_K']=max((max(0.,x['actual_room']['room_70']['K']-x['actual_room']['room_70']['hi']) for x in seq if x['actual_room']['room_70']['n']>0),default=0.)
  z['room70_false_vacant_steps']=sum(x['actual_room']['room_70']['n']>0 and x['targets'].get('room_70',{}).get('departure_counts',0)>=x['targets'].get('room_70',{}).get('room_cap',1) and x['targets'].get('room_70',{}).get('is_inferred_vacant',False) for x in seq)
  z['guard_calls_delta']=seq[-1]['guard_calls']-(rr[segment.start-1]['guard_calls'] if segment.start and segment.start>0 else 0)
  z['guard_room_action_delta']=seq[-1]['guard_room_actions']-(rr[segment.start-1]['guard_room_actions'] if segment.start and segment.start>0 else 0)
  if N==len(rr):z.update(raw_metres=receipts[k]['raw_meter'],end_tank_K=seq[-1]['tank_after_K'])
  return z
 analyses={k:{'prefix':metrics(k,rr,slice(0,1160)),'peak_window':metrics(k,rr,slice(950,1013)),'room70_inference_transitions':floor_guard_evidence(rr),'room70_at_peak':details(rr[1011])} for k,rr in allrows.items()}
 first_native_div=next((i for i,(a,b) in enumerate(zip(base,ref)) if a['targets']['room_70'].get('departure_counts')!=b['targets']['room_70'].get('departure_counts')),None)
 peak={k:details(rr[1011]) for k,rr in allrows.items()}
 result={'scope':'previously evaluated Denver5 diagnostic only; not held-out acceptance','steps':1160,'all_actual_per_room_occupancy_hashes_match':True,'exact_native_paths':{k:sha(paths[k]/'receipt.json') for k in paths},'first_room70_departure_count_divergence':first_native_div,'analyses':analyses}
 if a.candidate:
  candidate=allrows['candidate'];z=analyses['candidate']['prefix'];b=analyses['v68']['prefix'];v=analyses['v70']['prefix']
  compare=lambda base:{x:(z[x]-base[x],100*(z[x]/base[x]-1) if base[x] else None) for x in ('loss',*KEYS,'cold','hot','worst_cold_K','worst_hot_K','room70_peak_hot_K')}
  result['candidate_vs68']=compare(b);result['candidate_vs70']=compare(v)
  result['candidate_first_changed_action_vs70']=next((i for i,(x,y) in enumerate(zip(candidate,ref)) if x['action_digest']!=y['action_digest']),None)
  result['candidate_changed_action_count_vs70']=sum(x['action_digest']!=y['action_digest'] for x,y in zip(candidate,ref))
  result['passes_diagnostic_gates']={'no_larger_room70_hot_peak_than_stock':z['room70_peak_hot_K']<=b['room70_peak_hot_K'],'energy_and_carbon_strictly_lower_than_stock':z['energy']<b['energy'] and z['carbon']<b['carbon'],'aggregate_comfort_and_tails_non_regressive':all(z[x]<=b[x] for x in ('comfort','cold','hot','worst_cold_K','worst_hot_K'))}
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({k:{'prefix':v['prefix'],'room70_at_peak':v['room70_at_peak']} for k,v in analyses.items()},indent=2))
if __name__=='__main__':main()
