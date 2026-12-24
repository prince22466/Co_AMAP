"""Frozen V68/equal2/equal3 paired receipt; only evaluate, never tune."""
from pathlib import Path
import math,json
import numpy as np
W=Path(__file__).parent
records={k:json.loads((W/k/'result.json').read_text()) for k in ('v68','equal2','equal3','equal3_hold')}
traces={k:np.load(W/k/'traces.npz') for k in records}
actions={k:json.loads((W/k/'actions.json').read_text()) for k in records}
a=records['v68'];n=a['steps']
for k,b in records.items():
 for f in ('scenario','start','seed','steps','config_sha','occ','occupied_roomsteps'):assert a[f]==b[f],(k,f)
 for f in ('room','y'):np.testing.assert_array_equal(traces[k][f],traces['v68'][f])
 np.testing.assert_allclose(traces[k]['weighted'].mean(axis=0),b['scores'],rtol=0,atol=2e-15)
 assert len(actions[k])==n==432
def pct(x,y):return float((y/x-1)*100) if x else None
def compare(base,arm):
 a,b=records[base],records[arm];dx=traces[base];dy=traces[arm]
 period={}
 for label,q in [('first_day',slice(0,288)),('next_opening_05_10',slice(288,348)),('second_day_after_10',slice(348,432))]:
  p,r=dx['weighted'][q].mean(axis=0),dy['weighted'][q].mean(axis=0);period[label]=dict(relative_total_pct=pct(p.sum(),r.sum()),relative_components_pct=[pct(x,y) for x,y in zip(p,r)],K_steps_before=float(dx['deviations'][q].sum()),K_steps_after=float(dy['deviations'][q].sum()))
 rooms=['room_K_steps','worst_room_K_steps','opening_K_steps','opening_worst_room_K_steps','opening_max_K']
 # Side effects matter: action command equality, per-step observation/score trajectory, total energy,
 # plus actual OA/thermal guard counts for changes.
 return dict(base=base,arm=arm,case=a['scenario'],date=a['start'],steps=n,loss_before=a['loss'],loss_after=b['loss'],
             delta_pct=pct(a['loss'],b['loss']),comfort_energy_carbon_relative_pct=[pct(x,y) for x,y in zip(a['scores'],b['scores'])],
             raw_energy_diffs_kwh={k:b['meters'][k]-a['meters'][k] for k in a['meters']},
             tail_before=a['tail'],tail_after=b['tail'],room_stress={k:[a[k],b[k]] for k in rooms},
             action_differences=int(sum(x!=y for x,y in zip(actions[base],actions[arm]))),
             exact_action_sha=a['actions']==b['actions'],exact_weighted_trace=np.array_equal(dx['weighted'],dy['weighted']),exact_temperature_trace=np.array_equal(dx['temps'],dy['temps']),exact_all_meter_totals=a['meters']==b['meters'],
             period=period,occ_sha=a['occ'],config_sha=a['config_sha'],before_notebook_sha=a['notebook_sha'],after_notebook_sha=b['notebook_sha'],
             physical_audit=b.get('physical_audit'),native_counterfactual_equal_calls=b.get('equal2_calls'),tank_hold_steps=b.get('tank_hold_steps'),end_inventory_before=a.get('end_inventory'),end_inventory_after=b.get('end_inventory'))
res=[compare(x,y) for x,y in [('v68','equal3_hold'),('equal3','equal3_hold'),('equal2','equal3_hold')]]
(W/'combined_comparisons.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
