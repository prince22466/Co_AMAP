from pathlib import Path
import math,json,sys
D=Path(__file__).parent
records={}
for p in sorted(D.glob('*/result.json')):
 n=p.parent.parts[-1];tag,arm=n.rsplit('_',1);v=json.loads(p.read_bytes());records.setdefault(tag,{})[arm]=v
rows=[]
for tag,arms in records.items():
 if 'native' not in arms:continue
 a=arms['native']
 for arm,b in arms.items():
  if arm=='native':continue
  assert [a[k] for k in ('scenario','seed','steps','start','occ')]==[b[k] for k in ('scenario','seed','steps','start','occ')]
  rows.append(dict(case=tag,arm=arm,actions_change=(a['actions']!=b['actions']),base_loss=a['loss'],arm_loss=b['loss'],
                   relative_delta_pct=100*(b['loss']/a['loss']-1),comfort_energy_carbon_relative_pct=[100*(y/x-1) if x>0 else None for x,y in zip(a['scores'],b['scores'])],
                   raw_elec_delta_kwh=b['meters']['electric_total']-a['meters']['electric_total'],raw_gas_delta_kwh=b['meters']['gas_boiler']-a['meters']['gas_boiler'],
                   occ_cold_hot_steps_worstK_before=a['tail'],occ_cold_hot_steps_worstK_after=b['tail'],matched_occ=a['occ']))
print(json.dumps(rows,indent=2));(D/'paired.json').write_text(json.dumps(rows,indent=2)+'\n')
