"""Turn lower-cost continuous-duty relaxation into diverse actual binary
schedules. Fractional duty itself is NOT a legal actuator or measured result.
All schedules are refined with legal fixed runs and independently replayed."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=76);a=p.parse_args();r=Path(__file__).parent;root=r.parent
src='round2_fft_corrected_0_trials/round2_fft_corrected_score_inferred';rows=[json.loads(l)for l in (r/src/'trace.jsonl').open()];D=np.array([q['action']['discrete_action']for q in rows])[:,:3].astype(int);m=json.load(open(root/'delayed/meta.json'));names=sorted('room_'+str(i+1)for i in range(30));groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];CO=np.array([json.loads(l)['room_occ']for l in open(root/'delayed/results/baseline.jsonl')][:864]);occ=np.stack([(CO[:,g]>0).any(1)for g in groups],axis=1);op=json.load(open(r/'round2_coast_opportunities.json'));score=np.full(D.shape,100.)
for q in op:score[q['step'],q['ahu']]=q['peak_if_removed_K']
seen={D.tobytes()};out=[];records=[]
def add(label,run,mode='score_inferred'):
 run=np.array(run,int);h=run.tobytes()
 if h in seen:return
 seen.add(h);out.append(dict(id='round2_duty_'+label,source=src,mode=mode,run_schedule=run.tolist(),margin=.005,terminal=.004,outer=8,iterations=160,q_trust=25.,sat_trust=20.,p_trust=2.2));records.append(dict(id='round2_duty_'+label,on=run.sum(0).tolist(),on_total=int(run.sum()),changes=int((run!=D).sum())))
for f in sorted(r.glob('round2_relax_fft*relaxed_solution.npz')):
 z=np.load(f);u=z['u'];q=z['q'];tag=f.stem.replace('round2_relax_fft_','').replace('_relaxed_solution','');dem=np.stack([np.maximum(0,-q[:,ix]).max(1)for ix in groups],axis=1)
 for th in [.03,.08,.15,.22,.30,.40,.50,.65,.8]:
  add(f'{tag}_threshold{th}',u>=th)
  add(f'{tag}_remove_only{th}',(u>=th)&(D>0))
  # Keep opening and closing readiness: permit removal only where estimated
  # duty is low, coasting impulse indicates low risk, and not first occupied.
  opening=occ&~np.vstack([np.zeros((1,3),bool),occ[:-1]])
  run=(D>0)&((u>=th)|(score>.55)|opening);add(f'{tag}_coast_safe{th}',run)
 for period in [2,3,4,6,8,12]:
  for bias in [0.,.2,.5]:
   run=np.zeros_like(D);opening=occ&~np.vstack([np.zeros((1,3),bool),occ[:-1]])
   for g in range(3):
    for t in range(0,len(D),period):
     e=min(t+period,len(D));v=u[t:e,g];n=int(np.clip(np.round(v.sum()+bias),0,e-t));rank=np.argsort(v+0.12*dem[t:e,g]/max(.5,dem[t:e,g].max())+0.5*opening[t:e,g]);
     if n>0:run[t+rank[-n:],g]=1
   add(f'{tag}_block{period}_bias{bias}',run)
 for phase in [0.,.25,.5,.75]:
  run=np.zeros_like(D)
  for g in range(3):
   carry=(phase+g/3)%1-.5
   for t in range(len(D)):
    carry+=u[t,g];run[t,g]=int(carry>=.5);carry-=run[t,g]
  add(f'{tag}_diffusion{phase}',run)
# Keep divergent candidates from both sources by alternating family buckets.
from collections import defaultdict,deque
b=defaultdict(deque)
for x,y in zip(out,records):
 k=x['id'].split('_')[2:];f='_'.join(k[:2]);b[f].append((x,y))
chosen=[]
while len(chosen)<a.count and any(b.values()):
 for k,v in b.items():
  if v and len(chosen)<a.count:chosen.append(v.popleft())
Path(a.out).write_text(json.dumps([q[0]for q in chosen]));Path(a.out+'.receipt.json').write_text(json.dumps([q[1]for q in chosen],indent=2));print('generated',len(out),'selected',len(chosen))
