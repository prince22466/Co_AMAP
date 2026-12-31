"""Bounded replay verification only: never advance the simulator or read evaluator labels.
Use archived public observations, validate complete gateway actions against archived
winning commands. The trace never becomes an input except public_obs.
"""
import hashlib,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
r=Path(__file__).resolve().parent.parent;p=r/'v81_promotion';root=r.parent.parent
sys.path.insert(0,str(root/'repo'))
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
nb=p/'submission-nb - Version 81.ipynb';meta=json.loads((root/'delayed/meta.json').read_text());spec={k:SimpleNamespace(shape=(meta['n_'+k],))for k in ('continuous_action','discrete_action')};assert spec['continuous_action'].shape==(71,)
controller=load_controller(81,path=nb);g=controller.get_action.__globals__;assert g['V83_CONFIG']==json.loads((r/'round4/lp_open_risk.json').read_text())
# Run from unrelated cwd with no research module paths, model files or evaluator.
actor=controller(meta,spec);n=int(sys.argv[1])if len(sys.argv)>1 else 600
start=time.monotonic();mismatch=[];diff=0.;ticks=0
with (r/'round4/lp_open_risk_4109/trace.jsonl').open() as f:
 for i,line in enumerate(f):
  if i>=n:break
  data=json.loads(line);obs=np.asarray(data['public_obs'],np.float32);action=validate_action(actor.get_action(obs.copy()),spec);truth=data['action'];ticks+=1
  a=np.asarray(truth['continuous_action'],np.float32);d=np.asarray(truth['discrete_action'],np.int32)
  maxdiff=float(np.max(abs(a-action['continuous_action'])));diff=max(diff,maxdiff)
  if not np.array_equal(a,action['continuous_action']) or not np.array_equal(d,action['discrete_action']):mismatch.append((i,maxdiff,int(np.sum(d!=action['discrete_action']))))
  if (i+1)%144==0:print('step',i+1,'mismatches',len(mismatch),'maxdiff',diff,flush=True)
report={'steps':ticks,'mismatches':len(mismatch),'first_mismatches':mismatch[:10],'max_continuous_difference':diff,'wall_seconds':time.monotonic()-start,'callback_counters':dict(g['V82_COUNTER']),'notebook_sha256':hashlib.sha256(nb.read_bytes()).hexdigest(),'scope':'archived public-observation replay only; no physical simulation or evaluator feedback'}
(p/'replay_receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True);assert ticks==n and not mismatch
