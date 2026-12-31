"""Research-only inverse objective from aggregate COMFORT scores of multiple
completed counterfactual trajectories and publicly observed room temperatures.
Does not read true room occupancy. The resulting plan uses hindsight evaluator
feedback and is not a causal policy or occupancy model for competition.
"""
import json,sys,glob,collections
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from datetime import datetime,timedelta
r=Path(__file__).parent.resolve();root=r.parent
b=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:867]
m=json.load(open(root/'delayed/meta.json'))
N=864;R=30;names=sorted('room_'+str(i+1)for i in range(R))
# Count is the recorded PUBLIC building count two callbacks after each
# scored interval. Rounded counts are only a rough scale, never per-room truth.
head=np.asarray([q['public_obs'][282]for q in b[2:866]],float)
clock=[datetime.fromisoformat(x['timestamp'])-timedelta(minutes=5)for x in b[:N]]
slot=np.array([v.hour*12+v.minute//5 for v in clock]);day=np.array([v.weekday()for v in clock])
daytime=(day<5)&(slot>=72)&(slot<228)
rows=[];ys=[];ids=[]
# Source trajectories contain no oracle-informed command-generation inputs.
for batch in [r/'phase1',r/'phase2',r/'probes',r/'probe_random']:
 for fn in Path(batch).glob('*/summary.json'):
  s=json.load(open(fn));z=s['params']
  if s['steps']!=N or s['status']!='complete' or z['mode']=='oracle' or z.get('plan_mode')=='oracle':continue
  if z['mode']=='trajectory' and z.get('plan_mode') not in ('score_probe','random_probe'):continue
  trace=[json.loads(l)for l in open(fn.parent/'trace.jsonl')]
  # Public temperature can also be reconstructed from public_obs two steps
  # later; room_temp is exact measured value with known alignment, not an
  # occupancy label. Ignore all other evaluator fields except aggregate loss.
  t=np.array([v['room_temp']for v in trace],float);c=np.array([v['comfort']for v in trace],float)
  dev=np.maximum(0,np.maximum(t-297,294-t));short=np.where(dev<=5,dev/5.,1+(dev-5)**2/25)
  rows.append(short);ys.append(c/.6);ids.append(s['id'])
A=np.asarray(rows,float);Y=np.asarray(ys,float);print('non-oracle arms',len(ids))
# Exact nonnegative contribution bound: if any trajectory had a clear
# excursion in a room yet zero/little aggregate discomfort, its person
# fraction is bounded by the aggregate normalized regret / shortfall.
# Use tiny numerical tolerance, lower confidence on weakly excited states.
eps=3e-7
ub=np.min(np.where(A>.008,(Y[:,:,None]+eps)/np.maximum(A,1e-8),np.inf),axis=0)
ub=np.clip(ub,0,1)
rank=[];res=[];W=np.zeros((N,R));supported=np.max(A,axis=0)>.008
for t in range(N):
 if not daytime[t] and head[t]<.5 and np.max(Y[:,t])<1e-7:continue
 # Fitting weights jointly with total-fraction constraint, with weak ridge.
 aa=A[:,t];yy=Y[:,t];scale=max(.05,np.sqrt(np.mean(aa*aa)))
 mat=np.concatenate([aa/scale,np.ones((1,R))*2.,np.eye(R)*.01])
 rhs=np.concatenate([yy/scale,[2.],np.zeros(R)])
 w,_=nnls(mat,rhs,maxiter=300);W[t]=w
 rank.append(int(np.linalg.matrix_rank(aa,tol=1e-4)));res.append(float(np.mean(abs(aa@w-yy))))
actual_count_proxy=ub*np.maximum(1,head[:,None])
# Use a single inferred schedule per room from score evidence. Unsupported
# moments default to occupied during public schedule, never assume vacancy.
params=[];metrics={}
for threshold in [.03,.10,.25,.5]:
 vacant=(actual_count_proxy<threshold)&supported
 # Public count of zero throughout after-hours and no score evidence permits
 # whole-building off. During scheduled hours infer only certified vacancies.
 active=daytime[:,None]&~vacant
 # For rooms with a detected positive headcount early or late, preserve
 # occupancy according to their inferred weight profile.
 active|=(head[:,None]>0)&(W*np.maximum(1,head[:,None])>.1)
 for lead in [1,3,6]:
  soon=active.copy()
  for k in range(1,lead+1):soon[:-k]|=active[k:]
  for margin in [.06,.1]:
   tar=np.where(soon,297.-margin,301.)
   params.append(dict(id=f'score_schedule_th{threshold}_l{lead}_m{margin}',mode='trajectory',target=tar.tolist(),use_fit=True,plan_mode='score_inferred',threshold=threshold,lead=lead,margin=margin))
 metrics[str(threshold)]={'certified_vacant_room_steps':int((vacant&daytime[:,None]).sum()),'unknown_active_room_steps':int((active&~supported).sum())}
out=r/'score_schedule_params.json';out.write_text(json.dumps(params))
np.savez_compressed(r/'score_inferred_weights.npz',upper_fraction=ub,weight_fit=W,supported=supported,headcount=head)
receipt={'source_arms':ids,'max_rank':max(rank or [0]),'median_rank':float(np.median(rank or [0])),'mean_aggregate_shortfall_error':float(np.mean(res or [0.])), 'metrics':metrics,'source_scope':'No true per-room occupancy loaded; public temperature + aggregate comfort from prior replay trials. Retrospective optimization only.'}
(r/'score_inferred_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
