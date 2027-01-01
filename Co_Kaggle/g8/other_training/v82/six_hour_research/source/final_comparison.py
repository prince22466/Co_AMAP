"""Aggregate matched controller comparisons (no room IDs/commands/labels)."""
import json,numpy as np,collections
from pathlib import Path
R=Path(__file__).parent.resolve()
b=R/'../attempt_5/SG7_base_stock';base=json.load(open(b/'summary.json'));orig=.005511301218867411;target=orig*.92
runs=[]
for f in (R/'runs').glob('*/*/summary.json'):
 s=json.load(open(f))
 if s.get('status')=='complete' and s.get('steps')==4109 and s.get('physics')=='stock':runs.append((s,f.parent))
runs.sort(key=lambda t:t[0]['mean_losses']['total'])
best=runs[0]
lopeak=[r for r in runs if r[0]['peak_excursion_K']<=base['peak_excursion_K']]
both=[r for r in lopeak if r[0]['mean_losses']['comfort']<=base['mean_losses']['comfort']]
choices=[('promoted_reference',(base,b)),('best_loss',best)]
if lopeak and lopeak[0][1]!=best[1]:choices.append(('best_peak_nonworse',lopeak[0]))
if both and both[0][1] not in [r[1] for _,r in choices]:choices.append(('best_comfort_and_peak_nonworse',both[0]))
# Explicit representative prior raw model and combined pulse.
for k,d in [('raw_heat',R/'runs/raw_stack_retry/raw_base'),('raw_heat_pulse',R/'runs/raw_stack_retry/raw_pulse')]:
 if d.exists() and d not in [r[1] for _,r in choices]:choices.append((k,(json.load(open(d/'summary.json')),d)))
ref=[json.loads(l)for l in (b/'trace.jsonl').open()];out={}
for name,(s,d) in choices:
 rows=[json.loads(l)for l in (d/'trace.jsonl').open()]
 assert len(rows)==len(ref)==4109 and all(r['timestamp']==z['timestamp'] and r['room_occ']==z['room_occ']for r,z in zip(rows,ref)),d
 keys=('total','energy','carbon','comfort','chiller_kWh','fan_kWh','gas_kWh','pump_kWh')
 def group(f):
  groups=collections.defaultdict(list)
  for r in rows:groups[f(r)].append(r)
  return {k:dict(steps=len(rr),mean_loss=float(np.mean([r['total']for r in rr])),sums={v:float(np.sum([r[v]for r in rr]))for v in keys},peak_K=max(r['peak_excursion']for r in rr))for k,rr in groups.items()}
 def phase(r):
  h=int(r['timestamp'][11:13]);return 'opening_04_08'if 4<=h<8 else 'core_08_15'if 8<=h<15 else 'closing_15_19'if 15<=h<19 else 'night'
 loss=s['mean_losses']['total']
 out[name]=dict(stage=d.parent.name,arm=d.name,mean_losses=s['mean_losses'],meter_kWh=s['meter_kWh'],peak_K=s['peak_excursion_K'],reduction_vs_original_pct=100*(1-loss/orig),reduction_vs_promoted_pct=100*(1-loss/base['mean_losses']['total']),gap_to_target_pct=100*(loss/target-1),peak_change_K=s['peak_excursion_K']-base['peak_excursion_K'],comfort_change_pct=100*(s['mean_losses']['comfort']/base['mean_losses']['comfort']-1),daily=group(lambda r:r['timestamp'][:10]),phase=group(phase))
q=dict(original_V81=orig,promoted_V81=base['mean_losses']['total'],target=target,complete_arms=len(runs),target_met=best[0]['mean_losses']['total']<=target,comparisons=out,note='Matched stock 4109 steps, one scenario. The per-phase and daily sums are evaluator-only aggregates, not attributed to one action. No out-of-building transfer or leaderboard claim.')
(R/'final_comparison.json').write_text(json.dumps(q,indent=2,allow_nan=False))
print(json.dumps({k:{'loss':v['mean_losses']['total'],'peak':v['peak_K'],'comfort_change_pct':v['comfort_change_pct'],'vs_original_pct':v['reduction_vs_original_pct']}for k,v in out.items()},indent=2))
