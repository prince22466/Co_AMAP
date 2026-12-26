"""Aggregate the first-event native vs one-charge simulator pair."""
import json,sys
from pathlib import Path
import numpy as np
import hashlib
from compare import pair
native,single,out=map(Path,sys.argv[1:]);m=[np.load(p.with_suffix('.private-meter-npz.npz'),allow_pickle=False)['tick'] for p in (native,single)];baseline,candidate=m;p=pair(native,single);events=np.where(candidate[:,-2]>0)[0];assert len(events)==1 and candidate[:,-2].sum()==1;i=int(events[0]);lead=int(candidate[i,-1]);d=candidate-baseline;assert not np.any(d[:i]);
steps=[('charge',0,1),('scheduled_release_interval',lead,lead+1),('through_predicted_release',0,lead+1),('through_next_hour',0,12),('through_next_day',0,288),('to_end_of_episode',0,2592-i)];v={}
for label,lo,hi in steps:
    data=d[i+lo:i+hi];z=data.sum(axis=0);v[label]={k:float(n) for k,n in zip(('compressor_kWh','fan_kWh','gas_kWh','pump_kWh','heatpump_kWh','sum_loss','sum_energy_term','sum_carbon_term','sum_discomfort_term'),z)}
z=dict(case=p['case'],scope='Post-hoc mechanism check on same known FIT; no new tuning. One planned precharge followed by native controller for the rest of the 9-day episode. Native archive observation, action and metrics parity independently checked.',equal_before_event_steps=i,planned_cooling_displacement_minutes=lead*5,changed_commands=p['changed'],relative_pct=p['relative_pct'],strict_tail_failures=p['tail_failures'],net_deltas=v,amount_recovered_at_predicted_tick_pct=-100*v['scheduled_release_interval']['compressor_kWh']/v['charge']['compressor_kWh'],native_sha=p['baseline_sha256'],single_sha=p['candidate_sha256']);out.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
