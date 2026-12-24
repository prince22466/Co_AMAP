"""Aggregate completed fit/cal data-quality stats, never inspect sealed holdout."""
from pathlib import Path
import json,hashlib
import numpy as np
import os
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
idx=json.load((W/'data_index.json').open())
checks={v['id']:v for v in json.load(open(W/'validation_progress.json'))['completed_cases']}
result={}
for p in idx:
 if p['split']=='holdout':continue
 group=p['manifest'] if p['split']=='train' else 'stock_calibration'
 x=result.setdefault(group,dict(cases=0,steps=0,room_ticks=0,n_nonempty=0,n_room_change_events=0,label_distribution={},exact_gateway_checks=0,exact_reward_label_pairs=0,event_wrong_lag_pairs=0,weather_range_C=[None,None]))
 d=np.load(W/p['relative_data'],allow_pickle=False);y=d['count_now'];v=checks[p['id']]
 assert y.shape==(p['steps'],p['rooms']) and v['sum_reconciliation_error']==0.0
 x['cases']+=1;x['steps']+=p['steps'];x['room_ticks']+=p['roomticks'];x['n_nonempty']+=v['occupied_building_ticks'];x['n_room_change_events']+=v['arrival_departure_room_events'];x['exact_gateway_checks']+=p['steps'];x['exact_reward_label_pairs']+=round((p['steps']-2)*v['lag_audit'][1]['equal_vectors_fraction']);x['event_wrong_lag_pairs']+=round(v['lag_audit'][0]['occupied_or_departure_event_steps']*(1-v['lag_audit'][0]['event_vectors_equal_fraction'])) if v['lag_audit'][0]['event_vectors_equal_fraction'] is not None else 0
 for n,c in zip(*np.unique(y,return_counts=True)):x['label_distribution'][str(float(n))]=int(c)+x['label_distribution'].get(str(float(n)),0)
 idx_o=list(d['feature_names']).index('outdoor_K');a,b=float(np.nanmin(d['X'][:,:,idx_o])-273.15),float(np.nanmax(d['X'][:,:,idx_o])-273.15);prev=x['weather_range_C'];x['weather_range_C']=[a if prev[0] is None else min(a,prev[0]),b if prev[1] is None else max(b,prev[1])]
out=dict(groups=result,accessible_fit_cal_total=sum(d['room_ticks'] for d in result.values()),data_index_sha256=sha(W/'data_index.json'),holdout_sealed_not_read=True,note='Counts are supervised simulated room-step observations, correlated within whole episodes, not IID samples or actual people records.')
(W/'dataset_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
