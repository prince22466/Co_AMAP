"""Research-only archive replay stage, while parent owns simulator queue lock.
Select diverse high-quality, intermediate and poor complete trajectories from
both previously authorized command/loss archives. No replay becomes runtime
policy. Budget checked before launch and after each process.
"""
import json,os,sys,subprocess,hashlib,time,socket,argparse
from pathlib import Path
from datetime import datetime
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--deadline',type=float,required=True);p.add_argument('--max-replays',type=int,default=20);a=p.parse_args()
R=Path(__file__).parent.resolve();root=R.parent;py=root/'.venv/bin/python';invp=root/'attempt_5/compute.json';dest=R/'teacher_replays';dest.mkdir(exist_ok=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
archives=[R/'all_trajectories.npz',R/'round2_trajectories.npz']
chosen=[];pool=[];vectors=[]
for f in archives:
 with np.load(f,allow_pickle=False)as z:
  L=z['loss_components'][:,:,0].mean(1);ids=z['ids'];C=z['continuous_action'];D=z['discrete_action']
  # Feature sample only for diversity (NOT live features or query).
  # Use evenly spaced occupied-day and transition commands.
  sample=np.arange(0,864,5);vec=np.c_[C[:,sample,:].reshape(len(L),-1),D[:,sample,:].reshape(len(L),-1)*1.5]
  for j,l in enumerate(L):
   pool.append(dict(archive=str(f),index=j,id=str(ids[j]),loss=float(l)));vectors.append(vec[j].astype(np.float32))
V=np.stack(vectors);loss=np.array([r['loss']for r in pool]);order=np.argsort(loss)
# Every chosen trajectory has actual simulator results, choose best distinct
# and diverse mid/worse arms, not merely tiny perturbations of winner.
def add(ix):
 if ix not in chosen:chosen.append(int(ix))
add(order[0]);add(next(i for i in order if pool[i]['archive']!=pool[order[0]]['archive']))
dist=np.full(len(pool),np.inf)
for group,num in [(order[loss[order]<=.00535],7),(order[(loss[order]>.00535)&(loss[order]<=.0058)],5),(order[(loss[order]>.0058)&(loss[order]<=.008)],4),(order[(loss[order]>.008)&(loss[order]<=.018)],2)]:
 for _ in range(num):
  if len(chosen)>=a.max_replays:break
  avail=[i for i in group if i not in chosen]
  if not avail:break
  # Farthest from previously chosen action profiles; normalized by sample
  # length. High-quality groups remain quality constrained.
  mm=np.full(len(avail),np.inf)
  for j in chosen:mm=np.minimum(mm,np.mean(np.abs(V[avail]-V[j]),axis=1))
  add(avail[int(np.argmax(mm))])
sel=[pool[i]for i in chosen]
(dest/'selection.json').write_text(json.dumps(sel,indent=2));print('Selected',len(sel),'distinct trajectory profiles',flush=True)
q=list(enumerate(sel));active={};done=[];errors=[]
while q or active:
 inv=json.loads(invp.read_text());assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
 deadline=min(a.deadline,datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp())
 while q and len(active)<4 and time.time()<deadline-60:
  j,r=q.pop(0);path=dest/f'replay_{j:02}.npz'
  if path.is_file():done.append(j);continue
  log=(dest/f'replay_{j:02}.log').open('wb')
  proc=subprocess.Popen([str(py),str(R/'replay_archive.py'),'--archive',r['archive'],'--index',str(r['index']),'--out',str(path),'--deadline',str(deadline)],env=env,stdout=log,stderr=subprocess.STDOUT);active[j]=(proc,log)
 for j,(pr,f)in list(active.items()):
  rc=pr.poll()
  if rc is None:continue
  f.close();del active[j]
  if rc==0:done.append(j)
  else:errors.append(j)
  print('replay',j,'exit',rc,flush=True)
 if time.time()>deadline-15:q.clear()
 if time.time()>deadline:
  for pr,_ in active.values():
   if pr.poll()is None:pr.terminate()
 (dest/'progress.json').write_text(json.dumps(dict(done=done,errors=errors,active=list(active),queued=[j for j,_ in q]),indent=2))
 if q or active:time.sleep(2)
if len(done)<6:raise RuntimeError('insufficient exact replay trajectories')
if time.time()>a.deadline-30:raise TimeoutError('no training interval left')
# Fit bounded portable models. This is not a simulator, but respect cutoff.
remaining=max(1.,a.deadline-time.time())
with (dest/'training.log').open('wb')as f:
 rc=subprocess.run([str(py),str(R/'train_teacher.py'),str(dest),'--out',str(R/'teacher_models')],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=remaining).returncode
if rc:raise RuntimeError('teacher training failed, see training.log')
cfg={}
for name,alpha,relax,joint,close in [('prefix_1',.30,.3,True,False),('prefix_3',.65,.45,True,False),('development_1',.35,.35,True,False),('development_3',.65,.6,True,False),('development_3',.85,.85,False,True),('development_3',.45,.35,False,False)]:
 nm=f'teacher_{name}_m{alpha}_r{relax}_j{int(joint)}_c{int(close)}'
 cfg[nm]=dict(teacher=dict(model=f'teacher_models/teacher_{name}.json',mix=alpha,relax_K=relax,joint=joint,close_only=close,recovery_weight=.2))
(R/'teacher_configs.json').write_text(json.dumps(cfg,indent=2));print('Teacher candidate configs:',len(cfg),flush=True)
