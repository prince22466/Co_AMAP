"""Four independent episode arms, one common input, actual observed interaction."""
from pathlib import Path
import json,sys
w=Path(__file__).parent
P={n:w/'runs'/f'a1audit-{v}-1152' for n,v in [('V68','v68'),('inverse','equal3'),('tank','hold_only_frozen'),('both','equal3_hold')]}
if len(sys.argv)>1:P['tank']=Path(sys.argv[1])
d={k:json.loads((f/'receipt.json').read_text()) for k,f in P.items()}
acts={k:json.loads((f/'actions.json').read_text()) for k,f in P.items()}
def brief(a,b):
 x,y=d[a],d[b]
 for k in ('scenario','date','seed','config_sha','steps','occ','start_inventory'):assert x[k]==y[k],(a,b,k)
 deg=['cold','hot','worst_cold_K','worst_hot_K']
 h=lambda u,t:next(r for r in u['hours'] if r['t']==t) if t else dict(total=0.,comfort=0.,energy=0.,carbon=0.,rooms=dict(cold=0,hot=0))
 def window(start,end):
  xa,xb,ya,yb=h(x,start),h(x,end),h(y,start),h(y,end)
  return dict(steps=[start,end],delta_weighted_sums={k:(yb[k]-ya[k])-(xb[k]-xa[k]) for k in ('total','comfort','energy','carbon')},
     delta_occupied_roomsteps={k:yb['rooms'][k]-ya['rooms'][k]-xb['rooms'][k]+xa['rooms'][k] for k in ('cold','hot')})
 return dict(action_changes=sum(i!=j for i,j in zip(acts[a],acts[b])),all_pct=dict(loss=100*(1-y['loss_mean']/x['loss_mean']),**{k:100*(1-y['parts_sum'][k]/x['parts_sum'][k]) for k in x['parts_sum']}),
     raw_net_kWh_y_minus_x={k:y['meters'][k]-x['meters'][k] for k in x['meters']},
     delta_occupied_tails_y_minus_x={k:y['rooms'][k]-x['rooms'][k] for k in deg},
     end_inventory_kWh_y_minus_x={k:y['end_inventory'][k]-x['end_inventory'][k] for k in ('cvs','interior_mass','tank')},
     openings_6_to_10_local=[window(s,s+48) for s in range(0,1152,288)],days=[window(s,s+288) for s in range(0,1152,288)])
fields=lambda x: dict(loss=x['loss_mean'],**{k:v/x['steps'] for k,v in x['parts_sum'].items()})
v={k:fields(x) for k,x in d.items()}
out=dict(note='All percent values in all_pct are improvement. Raw kWh and opening differences are Y minus X; lower energy and discomfort are better. Interaction is signed actual arithmetic, not an estimate of unseen performance.',
    arms={k:dict(notebook_sha=x['notebook_sha'],weighted_loss_mean=v[k],roomsteps=x['rooms'],meters_kWh=x['meters'],tank_holds=x.get('tank_hold_steps',None),physical_audit=x['physical_audit'],terminal_inventory=x['end_inventory']) for k,x in d.items()},
    comparisons={f'{a}_to_{b}':brief(a,b) for a,b in [('V68','inverse'),('V68','tank'),('V68','both'),('tank','both'),('inverse','both')]},
    interaction_both_minus_inverse_minus_tank_plus_stock={k:v['both'][k]-v['inverse'][k]-v['tank'][k]+v['V68'][k] for k in v['V68']})
print(json.dumps(out,indent=2))
