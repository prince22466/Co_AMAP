"""Recover serialization after pilot-run1; frozen weights unchanged. CAL diagnostic only."""
from pathlib import Path
import json,sys,numpy as np
from train import load_episode,eval_style,STYLE,CAL,sha,require
root=Path(sys.argv[1]);out=Path(sys.argv[2]);lock=json.loads((out/'checkpoint_lock.json').read_text());fit=json.loads((out/'fit_lock.json').read_text());require(fit['cal_ids']==list(CAL),'CAL ids mismatch');cal=[load_episode(root,n) for n in CAL];require({e['climate'] for e in cal}=={'atlanta'} and not ({e['building'] for e in fit['fit']}&{e['building'] for e in cal}),'split leakage')
res={}
for s in STYLE:
    path=out/(s+'.npz');require(sha(path)==lock[s],'checkpoint hash mismatch');z=np.load(path,allow_pickle=False);p={k:z[k] for k in z.files if k not in ('mean','std')};res[s]=eval_style(cal,s,(p,z['mean'],z['std']),'historical CAL diagnostic; no threshold selection or new independent evaluation')
# Convert NumPy scalars without altering any numerical result.
(out/'cal_results.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v))))+'\n')
(out/'cal_receipt.json').write_text(json.dumps({'checkpoint_lock_sha256':sha(out/'checkpoint_lock.json'),'cal':[dict(name=e['name'],data_hash=e['data_hash'],climate=e['climate']) for e in cal],'result_sha256':sha(out/'cal_results.json'),'eval_source_sha256':sha(__file__),'training_source_sha256':fit['source_hashes']['train.py'],'note':'serialization corrected only, no refit/selection or independent data'},indent=2)+'\n')
for s,v in res.items():
 print(s,'count MAE',v['macro_count_mae'],'occupancy Brier',v['macro_occupancy_brier']);
 for h,x in v['macro'].items():print('  ',h,'AP',round(x['AP'],5),'Brier',round(x['Brier'],5),'alerts',x['alerts'])
