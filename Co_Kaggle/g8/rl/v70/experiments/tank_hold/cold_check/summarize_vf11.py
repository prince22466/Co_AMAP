"""Independent audit of frozen tank-retention development receipts."""
import argparse, datetime, hashlib, json, math
from pathlib import Path
KEYS=('energy','carbon','comfort')
GAS='gas_boiler'
ELECTRIC='electric_total'
def load(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def close(x,y): assert math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-10),(x,y)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--archive',type=Path,required=True,help='Exact vf11 archive containing receipt.json and native_trace.jsonl')
 p.add_argument('--baseline-meters',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();d=a.archive
 b,c=load(a.baseline_meters),load(a.candidate);r=load(d/'receipt.json')
 rows=[json.loads(line) for line in (d/'native_trace.jsonl').open()]
 assert b['case']==c['case']=='vf11' and b['scenario']==c['scenario']==r['scenario']=='building_train_1/fairbanks_1'
 assert r['seed']==786271 and r['actual_start']=='2023-10-10T05:45:00'
 assert c['candidate_sha256']=='1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce'
 assert r['notebook_sha256']==b['notebook_sha256']=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
 assert c['base_archive_sha256']==b['archived_trace_sha256']==sha(d/'native_trace.jsonl')
 assert b['collector_receipt_sha256']==sha(d/'receipt.json')
 assert b['all_archived_actions_observations_and_energy_meters_match'] is True
 assert c['all_occupancy_and_time_hashes_match'] is True
 assert len(rows)==len(b['rows'])==len(c['rows'])==b['steps']==c['steps']==339
 # Every baseline tick has archived action/observation parity affirmed by
 # meter_replay, and candidate evaluator checks occupancy hash parity directly.
 for n,(archive,base,cand) in enumerate(zip(rows,b['rows'],c['rows'])):
  assert base['t']==cand['t']==n
  assert archive['end']==base['end']==cand['end']
  if n:assert (datetime.datetime.fromisoformat(archive['end'])-datetime.datetime.fromisoformat(rows[n-1]['end'])).total_seconds()==300
  assert archive['occupied']==cand['occupied']
  close(sum(archive['parts'][k] for k in KEYS),base['loss'])
  close(archive['parts']['electric_kwh'],base['meters'][ELECTRIC]); close(archive['parts']['gas_kwh'],base['meters'][GAS])
 def metrics(warm,which):
  x=rows if which=='baseline' else c['rows'];rr=x[warm]
  y=b['rows'][warm] if which=='baseline' else rr
  n=len(rr);assert len(y)==n and n>0
  z={k:math.fsum(r['parts'][k] for r in rr)/n for k in KEYS}
  z.update(loss=sum(z.values()),occupied=sum(r['occupied'] for r in rr),cold=sum(r['parts']['cold'] if which=='baseline' else r['cold'] for r in rr),hot=sum(r['parts']['hot'] if which=='baseline' else r['hot'] for r in rr),
    worst_cold_K=max(r['extreme_K'][0] for r in rr),worst_hot_K=max(r['extreme_K'][1] for r in rr),raw_gas_kwh=math.fsum(r['meters'][GAS] for r in y),raw_electric_kwh=math.fsum(r['meters'][ELECTRIC] for r in y),
    first_end=rr[0]['end'],last_end=rr[-1]['end'])
  return z
 opening=next(i for i in range(12,len(rows)) if rows[i]['occupied'] and all(not x['occupied'] for x in rows[i-12:i]));assert c['following_opening_start']==opening
 i=next(i for i,r in enumerate(rows) if r['occupied'])
 full={which:metrics(slice(None),which) for which in ['baseline','candidate']}
 following={which:metrics(slice(opening,opening+12),which) for which in ['baseline','candidate']}
 for parts,ref in [(full,'{}'),(following,'opening_hour_{}')]:
  for w,result in parts.items():
   for k,v in c[ref.format(w)].items():close(v,result[k])
 assert full['baseline']['occupied']==full['candidate']['occupied']==5577
 def deltas(compare):
  base=compare['baseline'];cand=compare['candidate']
  return {k:cand[k]-base[k] for k in ('loss',*KEYS,'raw_gas_kwh','raw_electric_kwh','cold','hot','worst_cold_K','worst_hot_K')}
 opening_deltas=deltas(following);fulldeltas=deltas(full)
 # No eligibility credit for terminal excess bulk-water sensible energy.
 assert c['tank_inventory_check']['baseline_end_tank_K']==b['rows'][-1]['tank_K']
 assert c['tank_inventory_check']['candidate_end_tank_K']==c['rows'][-1]['tank_K']
 expected_change=c['rows'][-1]['tank_K']-b['rows'][-1]['tank_K']
 close(c['tank_inventory_check']['delta_storage_kwh'],expected_change*1.5*1000.*4180./3.6e6)
 out={'case':'vf11','candidate_sha256':c['candidate_sha256'],'native_sha256':r['notebook_sha256'],'config_sha256':r['config_sha256'],'seed':r['seed'],'scenario':r['scenario'],'exact_archive_sha256':sha(d/'native_trace.jsonl'),'baseline_meter_sha256':sha(a.baseline_meters),'candidate_receipt_sha256':sha(a.candidate),'steps':339,'full':full,'full_deltas_candidate_minus_v68':fulldeltas,'full_percent_change':{k:100.*v/full['baseline'][k] if full['baseline'][k] else None for k,v in fulldeltas.items()},'first_opening_hour':{w:metrics(slice(i,i+12),w) for w in full},'next_opening_hour':following,'next_opening_deltas_candidate_minus_v68':opening_deltas,'terminal_occupied_step':{w:metrics(slice(-1,None),w) for w in full},'terminal_tank':c['tank_inventory_check'],'hold_steps':c['hold_steps'],'first_changed_action_tick':c['first_action_change'],'gate':{'loss_at_least_ten_percent_lower':full['candidate']['loss']<=.9*full['baseline']['loss'],'energy_and_carbon_strictly_lower':fulldeltas['energy']<0 and fulldeltas['carbon']<0,'comfort_and_full_room_tails_no_worse':all(fulldeltas[k]<=0 for k in ('comfort','cold','hot','worst_cold_K','worst_hot_K')),'next_opening_room_tails_no_worse':all(opening_deltas[k]<=0 for k in ('comfort','cold','hot','worst_cold_K','worst_hot_K'))}}
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
