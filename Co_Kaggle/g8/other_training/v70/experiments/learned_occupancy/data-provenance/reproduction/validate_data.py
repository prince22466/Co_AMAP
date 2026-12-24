"""Verify receipts, exact timestamp/label causality and disjoint split contract; no model fitting."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from spec import ROOM_FEATURES,GLOBAL_FEATURES
import os
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
def align(path):
 r=json.load((path/'receipt.json').open());file=path/'data.npz';assert hashlib.sha256(file.read_bytes()).hexdigest()==r['data_sha256']
 d=np.load(file,allow_pickle=False);T,R,F=d['X'].shape
 assert tuple(d['feature_names'])==ROOM_FEATURES and tuple(d['global_feature_names'])==GLOBAL_FEATURES
 assert (T,R,F)==tuple(r['shape']) and len(set(d['room_names']))==R
 assert d['global_X'].shape==(T,len(GLOBAL_FEATURES));assert np.array_equal(d['X_valid'],np.isfinite(d['X']))
 assert np.array_equal(d['global_valid'],np.isfinite(d['global_X']))
 now,forecast=d['count_now'],d['count_action'];assert now.shape==(T,R)==forecast.shape
 assert np.isfinite(now).all() and (now>=0).all() and np.isfinite(forecast).all() and (forecast>=0).all()
 def times(k):return np.array([s.replace('Z','').replace(' ','T') for s in d[k]],dtype='datetime64[s]')
 q,a,b,c,e=(times(k) for k in ('decision_time','label_start','label_end','action_label_start','action_label_end'))
 dt=np.timedelta64(5,'m')
 assert np.all(q[1:]-q[:-1]==dt);assert np.all(b==q) and np.all(a==q-dt)
 assert np.all(c==q+dt) and np.all(e==q+2*dt)
 g=d['global_X'];N=np.floor(now.sum(1));scale=r['headcount_normalizer']
 rec=np.max(np.abs(g[:,0]*(scale+1.)+scale-N));assert rec<1e-4
 integral=bool(np.allclose(now,np.rint(now),atol=1e-8,rtol=0.0))
 nonempty=N>0;change=np.r_[False,np.any(now[1:]!=now[:-1],axis=1)]
 match=[]
 for lag in (1,2):
  same=(forecast[:-lag]==now[lag:]).all(1);events=(change[lag:]|change[:-lag])&nonempty[lag:]
  match.append(dict(lag=lag,temporal_intervals_identical=bool(np.all(e[:-lag]==b[lag:]) and np.all(c[:-lag]==a[lag:])),
      equal_vectors_fraction=float(same.mean()) if len(same) else None,
      occupied_or_departure_event_steps=int(events.sum()),event_vectors_equal_fraction=float(same[events].mean()) if events.any() else None))
 example=None
 if nonempty.any():
  t=int(np.flatnonzero(nonempty&change)[0] if np.any(nonempty&change) else np.flatnonzero(nonempty)[0]);i=int(np.argmax(now[t]));example=dict(decision_time=str(q[t]),label_interval=[str(a[t]),str(b[t])],reward_interval=[str(c[t]),str(e[t])],gateway_count=float(g[t,0]),offline_room_counts_sum=float(now[t].sum()),example_room_pos=i,room_count_label=float(now[t,i]),room_features={n:float(v) if np.isfinite(v) else None for n,v in zip(ROOM_FEATURES,d['X'][t,i])})
 return dict(id=r['plan']['id'],split=r['plan']['split'],T=T,R=R,roomticks=T*R,occupied_building_ticks=int(nonempty.sum()),empty_building_ticks=int((~nonempty).sum()),room_transition_ticks=int(change.sum()),arrival_departure_room_events=int(np.sum(now[1:]!=now[:-1])),sum_reconciliation_error=float(rec),all_integral_labels=integral,observed_count_range=[float(now.min()),float(now.max())],lag_audit=match,example=example)
def main():
 m=json.load((HERE/'manifest.json').open());p=m['plans'];ex=[v for v in p if not v.get('defer')];f=set(m['forbidden_pairs']);assert not any(v['scenario'] in f for v in ex)
 groups={s:{d['scenario'].split('/')[0] for d in ex if d['split']==s} for s in ('train','validation','holdout')}
 for i,a in enumerate(groups):
  for b in list(groups)[i+1:]:assert not groups[a]&groups[b]
 ts={s:{d['start'] for d in ex if d['split']==s} for s in groups};assert len(set.union(*ts.values()))==sum(map(len,ts.values()))
 aug=json.load((HERE/'manifest_augmentation.json').open())
 assert aug['parent_stock_manifest_sha256']==hashlib.sha256((HERE/'manifest.json').read_bytes()).hexdigest()
 for d in aug['plans']:
  assert d['split']=='train' and d['provenance']=='train_only_synthetic_occupancy_assignment_real_simulator'
  assert d['scenario'] not in f and d['scenario'].split('/')[0] in groups['train']
  assert d['occupancy_assignment_override'] in (1,3)
 seasonal=json.load((HERE/'manifest_seasonal.json').open())
 assert seasonal['parent_stock_manifest_sha256']==hashlib.sha256((HERE/'manifest.json').read_bytes()).hexdigest()
 for d in seasonal['plans']:
  assert d['split']=='train' and d['provenance']=='extra_public_weather_window_real_simulator'
  assert d['scenario'] not in f and d['scenario'].split('/')[0] in groups['train']
  assert 'occupancy_assignment_override' not in d
 complete=[]
 for d in ex+aug['plans']+seasonal['plans']:
  if d['split']=='holdout':continue
  u=W/'episodes'/d['id']
  if (u/'receipt.json').exists():complete.append(align(u))
 print(json.dumps(dict(completed_cases=complete,layout_split={k:sorted(v) for k,v in groups.items()},protected_pairs_not_generated=True,manifest_sha256=hashlib.sha256((HERE/'manifest.json').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':main()
