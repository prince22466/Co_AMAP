"""Reproduce causal-lag, feature-validity and native false-vacancy audits.
Only completed training episodes are used for lag/native baseline; calibration feature masks
may be checked for QA. Never read a heldout or sealed path.
"""
from pathlib import Path
import json
import numpy as np
import os
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
native,lagged,validity=[],[],[]
for p in json.load(open(W/'data_index.json')):
 if p['split']=='holdout':continue
 d=np.load(W/p['relative_data'],allow_pickle=False)
 y=d['count_now'];v=d['native_vacant'];nz=d['global_X'][:,0]>0
 f=d['X_valid'].mean(axis=(0,1));g=d['global_valid'].mean(0)
 validity.append(dict(id=p['id'],room_features_nonfinite=[(str(n),float(v)) for n,v in zip(d['feature_names'],f) if v<.997],global_features_nonfinite=[(str(n),float(v)) for n,v in zip(d['global_feature_names'],g) if v<.997]))
 if p['split']!='train':continue
 occ=y[nz]>0;pv=v[nz];tp=np.sum(pv&~occ);fp=np.sum(pv&occ)
 native.append(dict(id=p['id'],nonnull_ticks=int(nz.sum()),candidate_roomticks=int(pv.size),actual_empty=int((~occ).sum()),actual_occupied=int(occ.sum()),native_vacancy_predictions=int(pv.sum()),native_true_vacancies=int(tp),native_false_vacancies=int(fp),vacant_precision=float(tp/max(1,tp+fp)),vacant_recall=float(tp/max(1,(~occ).sum())),occupied_false_vacancy_rate=float(fp/max(1,occ.sum()))))
 fn=list(d['feature_names']);x=d['X'];sig=x[:,:,fn.index('innovation_centered_kW')];stable=x[:,:,fn.index('stable')]>0
 dy=np.diff(y,axis=0,prepend=y[:1]);rows=[]
 for lag in (0,1,2,3):
  change=dy[:-lag] if lag else dy;z=sig[lag:] if lag else sig;st=stable[lag:] if lag else stable
  one=dict(lag=lag)
  for lab,mask in [('arrival',change>0),('departure',change<0)]:
   one[lab]={'n':int(mask.sum()),'median_kW':float(np.median(z[mask])) if mask.any() else None,'stable_fraction':float(st[mask].mean()) if mask.any() else None,'stable_median_kW':float(np.median(z[mask&st])) if (mask&st).any() else None}
  rows.append(one)
 lagged.append(dict(id=p['id'],rows=rows))
for f,x in [('fit_native_vacancy_stats.json',native),('feature_validity_audit.json',validity),('fit_only_lag_signal_multi.json',lagged)]:
 (W/f).write_text(json.dumps(x,indent=2))
print(f'Fit-only native/lag stats for {len(native)} training sequences; validity for {len(validity)} fit/cal sequences')
