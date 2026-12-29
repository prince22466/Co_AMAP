"""Public-only passive evidence audit; historical coverage, not action regret."""
import argparse,json,collections
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive',type=Path,required=True,help='directory containing full/trace.jsonl and full_io/contract.json')
p.add_argument('--output',type=Path,required=True,help='output diagnostic JSON')
args=p.parse_args()
archive=args.archive.resolve()
con=json.loads((archive/'full_io/contract.json').read_text())
obs={x['id']:i for i,x in enumerate(con['observations'])}
runs={x['command']:x['index'] for x in con['actions']['discrete']}
groups=con['building']['ahu_zone_assignments']
lo,hi=con['building']['comfort_temp_window']
hist=[];counts=collections.Counter();drifts=collections.defaultdict(list)
for line in (archive/'full/trace.jsonl').open():
    row=json.loads(line)
    x=np.array(row['request']['readings_native'])
    d=np.array(row['gateway_action']['discrete_action'])
    t=row['request']['clock']
    comfort=bool(x[obs['comfort_mode_now']]>=.5)
    occupied=bool(x[obs['num_occupants']]>0)
    regime='comfort_occupied' if comfort and occupied else ('comfort_empty' if comfort else 'eco')
    for ahu,rs in groups.items():
        temps=[obs['VAV_'+r.split('_')[-1]+'_zone_air_temperature_sensor'] for r in rs]
        valves=[obs['VAV_'+r.split('_')[-1]+'_reheat_valve_percentage_command'] for r in rs]
        run=runs.get(ahu+'_supervisor_run_command')
        if run is None:raise ValueError((ahu,runs))
        flow=obs['ahs_'+ahu+'_supply_air_flowrate_sensor']
        counts[(regime,ahu,'actions')]+=1
        counts[(regime,ahu,'command_off')]+=int(d[run]==0)
        if d[run] and np.all((x[temps]>=lo)&(x[temps]<=hi)):
            counts[(regime,ahu,'running_all_measured_in_comfort')]+=1
        if len(hist)<3:continue
        old_x,_,_=hist[-1]
        _,lag_d,lag_regime=hist[-2]
        _,old_d,old_regime=hist[-3]
        if lag_d[run] or regime!=lag_regime or regime!=old_regime:continue
        # Both endpoints show exactly zero measured airflow and zero reheat command,
        # and a two-call aligned OFF action. Fail closed on missing/invalid data.
        if (not np.isfinite(x[temps]).all() or not np.isfinite(old_x[temps]).all() or
            not (abs(x[flow])<1e-8 and abs(old_x[flow])<1e-8) or
            np.any(abs(x[valves])>1e-8) or np.any(abs(old_x[valves])>1e-8)):continue
        phase='first_off' if old_d[run] else 'settled_off'
        key=(regime,ahu,phase)
        counts[key]+=1
        drifts[key].extend((x[temps]-old_x[temps]).tolist())
    hist.append((x,d,regime))
    hist=hist[-3:]
result={'scope':'public archive only; not causal replay counterfactual; no evaluator labels read into policy','counts':[dict(regime=r,ahu=a,event=e,count=int(v)) for (r,a,e),v in sorted(counts.items())],
        'passive_room_drift_K_per_5min':[dict(regime=r,ahu=a,phase=p,room_samples=len(v),median=float(np.median(v)),q05=float(np.quantile(v,.05)),q95=float(np.quantile(v,.95)),abs_q95=float(np.quantile(np.abs(v),.95))) for (r,a,p),v in sorted(drifts.items())]}
args.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
