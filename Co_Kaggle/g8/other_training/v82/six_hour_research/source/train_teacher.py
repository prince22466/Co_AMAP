"""Outcome-weighted behavior cloning on factual archived simulator replays.
It learns reusable local room-service suggestions, NOT a lookup of earlier
commands or a live loss oracle. Split by chronology, then fit a separately
marked same-building development model to all 72 hours.
"""
import argparse,json,collections,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from teacher_model import PortableForest
p=argparse.ArgumentParser();p.add_argument('replay',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
# Some historical best branches used a nearby floating point solver
# path. Retest the two strongest exact command files with the documented
# tiny per-step/mean loss tolerance, using newly measured factual states.
# Training is launched only AFTER the replay queue is idle; serial retries
# remain inside the parent's authorization and timeout.
selpath=a.replay/'selection.json';invp=Path(__file__).parent.parent/'attempt_5/compute.json'
if selpath.is_file() and invp.is_file():
 sel=json.loads(selpath.read_text());inv=json.loads(invp.read_text())
 cutoff=min(datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()-90,time.time()+240)
 def retry(j):
  path=a.replay/f'replay_{j:02}.npz'
  if not path.is_file() and time.time()<cutoff-45:
   r=sel[j]
   with (a.replay/f'replay_{j:02}_retry.log').open('wb')as f:
    subprocess.run([sys.executable,str(Path(__file__).parent/'replay_archive.py'),'--archive',r['archive'],'--index',str(r['index']),'--out',str(path),'--deadline',str(cutoff)],stdout=f,stderr=subprocess.STDOUT)
 # Original preparation queue has already joined every child.
 with ThreadPoolExecutor(max_workers=min(4,int(inv['max_parallel'])))as ex:list(ex.map(retry,range(len(sel))))
rs=[]
for f in sorted(a.replay.glob('*.npz')):
 with np.load(f,allow_pickle=False)as v:
  r={k:v[k]for k in v.files}
 if len(r['steps'])==864 and np.array_equal(r['steps'],np.arange(864)):rs.append(r)
if len(rs)<6:raise RuntimeError('need at least six verified factual replay trajectories')
loss=np.stack([q['loss']for q in rs]);avg=loss.mean(1)
# Cost includes PRECEDING 12 steps to penalize prior prepaid preconditioning,
# and next 36 steps to account for thermal debt. Offline training only.
v=np.pad(np.cumsum(loss,axis=1),((0,0),(1,0)));idx=np.arange(864);start=np.maximum(0,idx-12);stop=np.minimum(864,idx+36);window=(v[:,stop]-v[:,start])/(stop-start)
best=window.min(0);margin=np.maximum(0.,window-best)
quality=np.exp(-margin/.0007)*np.exp(-(avg-avg.min())[:,None]/.0015)
quality=np.maximum(.015,quality)
X=np.stack([r['X']for r in rs]);GX=np.stack([r['G']for r in rs]);Q=np.stack([r['Q']for r in rs]);S=np.stack([r['S']for r in rs]);active=np.stack([r['active']for r in rs])
# Include bad trajectories at lower weight so tree leaves do not merely
# interpolate on one lucky path. No access to offline scores in inference.
def fit(mask,strong):
 w=quality**strong
 x=X[mask];q=Q[mask];gx=GX[mask];s=S[mask];ww=w[mask]
 # Rebalance sparse actions (otherwise many idle rooms dominate).
 wr=(ww[:,None]*(.4+.6*np.clip(q,.0,1.))).ravel()
 M=ExtraTreesRegressor(n_estimators=24,max_depth=7,min_samples_leaf=40,max_features=.8,n_jobs=2,random_state=202701)
 M.fit(x.reshape(-1,x.shape[-1]),q.ravel(),sample_weight=wr)
 A=ExtraTreesRegressor(n_estimators=16,max_depth=6,min_samples_leaf=25,max_features=.9,n_jobs=2,random_state=202702)
 A.fit(gx.reshape(-1,gx.shape[-1]),s.ravel(),sample_weight=np.repeat(ww,gx.shape[1]))
 return M,A
def portable(m):
 return [dict(feature=t.tree_.feature.tolist(),threshold=t.tree_.threshold.tolist(),left=t.tree_.children_left.tolist(),right=t.tree_.children_right.tolist(),value=np.round(t.tree_.value[:,0,0],7).tolist())for t in m.estimators_]
chron=np.broadcast_to(idx,(len(rs),len(idx)))<576
train=active&chron;test=active&~chron
fits={}
for strength in (1.,3.):
 M,A=fit(train,strength);xt=X[test];qt=Q[test];gt=GX[test];st=S[test]
 pred=M.predict(xt.reshape(-1,xt.shape[-1]));pp=A.predict(gt.reshape(-1,gt.shape[-1]))
 err=float(np.mean(abs(pred-qt.ravel())));se=float(np.mean(abs(pp-st.ravel())))
 # Assert portable evaluator equivalent on held-out states.
 mp=PortableForest(portable(M));ap=PortableForest(portable(A))
 assert np.max(abs(mp.predict(xt.reshape(-1,xt.shape[-1]))-pred))<2.e-5
 assert np.max(abs(ap.predict(gt.reshape(-1,gt.shape[-1]))-pp))<2.e-5
 fits[str(strength)]=dict(heldout_Q_MAE=err,heldout_normalized_SAT_MAE=se)
 # Calendar-separated model retained; development all-three-days model
 # separately identifiable. Both must be physically tested on full 4109.
 for name,models in [('prefix', (M,A)),('development',fit(active,strength))]:
  m,s=models
  md=dict(room=portable(m),ahu=portable(s),strength=strength,training_steps=576 if name=='prefix'else 864,features=X.shape[-1],group_features=GX.shape[-1],note='Same Singapore 7 offline development; no stored trajectory, room identity, absolute date or score query at inference.')
  (a.out/f'teacher_{name}_{int(strength)}.json').write_text(json.dumps(md,separators=(',',':')))
receipt=dict(replays=len(rs),trajectory_ids=[str(r['id'])for r in rs],loss_min=float(avg.min()),loss_max=float(avg.max()),loss_error_max=max(float(r['loss_error'])for r in rs),mean_loss_error_max=max(float(r.get('mean_loss_error',0.))for r in rs),fit=fits,train_room_rows=int(train.sum()*X.shape[2]),holdout_room_rows=int(test.sum()*X.shape[2]),note='Actual replay state, not mismatched historical observation. Chronological training only first 576 elapsed steps, test 288. No control improvement claim.')
(a.out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
