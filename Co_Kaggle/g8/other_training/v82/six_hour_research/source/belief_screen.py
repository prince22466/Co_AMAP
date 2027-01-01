"""Fixed factual trace evaluation for causal daily posterior mixing.
Actual per-room counts are evaluator labels only, never input to DailyBelief.
Split after first week; second week is reported separately.
"""
import json,itertools,datetime
from pathlib import Path
import numpy as np
from daily_belief import DailyBelief
from sklearn.metrics import average_precision_score
R=Path(__file__).parent
rows=[json.loads(l)for l in (R.parent/'attempt_5/SG7_base_stock/trace.jsonl').open()]
obsidx=json.loads((R.parent/'attempt_5/SG7_base_stock/meta_public.json').read_text())['observation_field_names'].index('num_occupants')
valid=[r for r in rows if 'estimated_count'in r]
assert len(valid)==len(rows)
P=np.asarray([r['estimated_occupied_probability']for r in rows]);M=np.asarray([r['estimated_count']for r in rows]);Y=np.asarray([r['actor_order_occupancy']for r in rows]);N=np.asarray([r['public_obs'][obsidx]for r in rows]);ts=[datetime.datetime.fromisoformat(r['timestamp'])-datetime.timedelta(minutes=5)for r in rows]
S=np.array([t.hour*12+t.minute//5 for t in ts]);W=np.array([t.weekday()<5 for t in ts]);phase=np.array([0 if t.hour<6 else 1 if t.hour<8 else 2 if t.hour<15 else 3 if t.hour<19 else 4 for t in ts])
def metrics(p,m,split):
 out={}
 for name,mask in [('all',split),('opening',split&(phase<=1)&W),('closing',split&(phase==3)&W),('work',split&(phase>=1)&(phase<=3)&W)]:
  if not mask.any():continue
  y=Y[mask];q=p[mask];mu=m[mask];op=y>0
  out[name]=dict(count_mae=float(np.mean(abs(mu-y))),brier=float(np.mean((q-op)**2)),ap=float(average_precision_score(op.ravel(),q.ravel()))if op.any()else None,vacancy_ap=float(average_precision_score((~op).ravel(),(1-q).ravel()))if (~op).any()else None,false_vacancy=float(np.mean(q[op]<.1))if op.any()else 0.,vacancy_recall=float(np.mean(q[~op]<.1)),occupied_person_mass_released=float(y[q<.1].sum()/max(1.,y.sum())))
 return out
configs=[]
for b,proj,mode,span in itertools.product((.2,.45,.75,1.),(False,True),('linear','logit'),(0,2)):
 configs.append(dict(blend=b,projection=proj,mode=mode,span=span,days_min=1,trend=.3,floor=.003))
first=np.arange(len(rows))<2016;second=~first
results=[dict(name='base',config={},first=metrics(P,M,first),second=metrics(P,M,second))]
for j,c in enumerate(configs):
 d=DailyBelief(P.shape[1],**c);q=np.zeros_like(P);m=np.zeros_like(M)
 for i in range(len(P)):q[i],m[i],_=d.update(S[i],W[i],P[i],M[i],N[i])
 r=dict(name=f'belief_{j:02}',config=c,first=metrics(q,m,first),second=metrics(q,m,second))
 results.append(r)
 if j%4==0:print(j,r['first']['work'],flush=True)
(R/'belief_screen.json').write_text(json.dumps(results,indent=2))
# Prioritize lower erroneous release of real occupants, plus improved
# occupancy probabilities on critical timings. Closed-loop scoring mandatory.
base=results[0]['first']
def obj(r):
 t=r['first'];return sum(t[k]['brier']/max(1.e-6,base[k]['brier'])+.6*(1-t[k]['vacancy_ap'])/max(.01,1-base[k]['vacancy_ap'])+.2*t[k]['occupied_person_mass_released']/max(.001,base[k]['occupied_person_mass_released']) for k in ('opening','closing','work'))
rank=sorted(results[1:],key=obj)
for q in rank[:8]:print(q['name'],obj(q),q['config'],q['second']['work'],flush=True)
