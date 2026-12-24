"""Independent actual-loss comparison and event count. Does not tune or select any controller."""
import json
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent
a,b=[json.loads((W/k/'result.json').read_text()) for k in ('v68','equal2')]
for k in ('scenario','start','seed','steps','config_sha','occ','occupied_roomsteps'):assert a[k]==b[k],k
as_,bs=[np.load(W/k/'traces.npz') for k in ('v68','equal2')]
np.testing.assert_array_equal(as_['room'],bs['room']);np.testing.assert_array_equal(as_['y'],bs['y'])
assert as_['weighted'].shape==bs['weighted'].shape==(432,3)
for j,r in [(as_,a),(bs,b)]:np.testing.assert_allclose(j['weighted'].mean(axis=0),r['scores'],rtol=0,atol=2e-15)
act=[json.loads((W/k/'actions.json').read_text()) for k in ('v68','equal2')]
change=int(sum(x!=y for x,y in zip(*act)))
rel=lambda x,y: 100*(y/x-1) if x else None
keys=['comfort','energy','carbon']
opening=slice(288,348)
period={}
for k,m in [('first_day',slice(0,288)),('next_opening',opening),('second_day_follow',slice(348,432))]:
 x=as_['weighted'][m].mean(axis=0);y=bs['weighted'][m].mean(axis=0)
 period[k]={'base_weighted':x.tolist(),'equal2_weighted':y.tolist(),'relative_total_pct':rel(x.sum(),y.sum()),'relative_components_pct':[rel(u,v) for u,v in zip(x,y)]}
metrics=['room_K_steps','worst_room_K_steps','opening_K_steps','opening_worst_room_K_steps','opening_max_K']
result=dict(case=a['scenario'],date=a['start'],steps=a['steps'],native_loss=a['loss'],frozen_equal2_loss=b['loss'],delta_pct=rel(a['loss'],b['loss']),parts={k:{'native':x,'equal2':y,'delta_pct':rel(x,y)} for k,x,y in zip(keys,a['scores'],b['scores'])},native_tail=a['tail'],equal2_tail=b['tail'],act_changes=change,matched_occupancy_sha=a['occ'],raw_energy_kwh={k:{'native':a['meters'][k],'equal2':b['meters'][k],'diff':b['meters'][k]-a['meters'][k],'delta_pct':rel(a['meters'][k],b['meters'][k])} for k in a['meters']},room_stress={k:{'native':a[k],'equal2':b[k],'delta_pct':rel(a[k],b[k])} for k in metrics},period=period,actual_audit=b.get('physical_audit'),equal2_calls=b['equal2_calls'],baseline_config_hash=a['config_sha'],v68_hash=a['notebook_sha'],equal2_hash=b['notebook_sha'],aggregate_accept=(b['loss']<=.9*a['loss'] and all(y<x for x,y in zip(a['scores'][1:],b['scores'][1:])) and b['scores'][0]<=a['scores'][0]),comfort_aggregate_nonregress=(b['scores'][0]<=a['scores'][0]),comfort_tail_nonregress=(max(b['tail'][2:])<=max(a['tail'][2:]) and b['opening_worst_room_K_steps']<=a['opening_worst_room_K_steps']),start_inventory_equal2=b.get('start_inventory'),end_inventory_equal2=b.get('end_inventory'),start_inventory_native=a.get('start_inventory'),end_inventory_native=a.get('end_inventory'),notes="36-hour development comparison only; not full V67 comparator and not full episode. Rebound after end horizon is not tested. No new parameter tuning.")
(W/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
