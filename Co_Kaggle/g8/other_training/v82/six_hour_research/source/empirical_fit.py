"""Fit action sensitivity from same time/room contrasts across verified
factual archived replays; learned passive predictor uses causal public X.
Training labels are public-temperature changes, never hidden occupancy or loss.
"""
from pathlib import Path
import json,numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
R=Path(__file__).parent;src=R/'teacher_replays';out=R/'empirical_models';out.mkdir(exist_ok=True)
rs=[dict(np.load(f,allow_pickle=False))for f in sorted(src.glob('*.npz'))];X=np.stack([r['X']for r in rs]).astype(float);Q=np.stack([r['Q']for r in rs]).astype(float);T=X[:,:,:,0]*3
# Lag is measured from the public observations; matched t, room trajectories
# have equal weather/occupancy exogenous state but different prior histories.
# Ridge contrasts condition on causal history temperature/flow differences.
x=X[:,:-2];q=Q[:,:-2];y=T[:,2:]-T[:,:-2];idx=np.arange(x.shape[1]);train=np.broadcast_to(idx[None,:,None]<574,q.shape);hold=np.broadcast_to(idx[None,:,None]>=576,q.shape)
# Exclude floor-only weak/no excitation from sensitivity estimation.
xx=x-x.mean(0);dq=q-q.mean(0);dy=y-y.mean(0);m=train&(abs(dq)>.005)
Z=np.c_[xx[m],dq[m]];reg=Ridge(alpha=15.,fit_intercept=False).fit(Z,dy[m]);beta=float(np.clip(-reg.coef_[-1],.3,4.))
print('beta',beta,flush=True)
# Fit stationary, action-independent free-temperature prediction; clip
# anomalies, avoid stratifying on hidden room identity/scores.
passive=y+beta*q
# For cold start use optional compact linear and nonlinear priors. Unit
# labels are K based on three K comfort-width in this development scenario;
# runtime rescales by actual building comfort width.
receipts=[]
for which,mask in [('prefix',train),('development',train|hold)]:
 for b in (beta,1.56,2.0):
  target=y+b*q
  m=ExtraTreesRegressor(n_estimators=16,max_depth=8,min_samples_leaf=55,max_features=.8,n_jobs=2,random_state=202701)
  m.fit(x[mask],target[mask]);trees=[dict(feature=t.tree_.feature.tolist(),threshold=t.tree_.threshold.tolist(),left=t.tree_.children_left.tolist(),right=t.tree_.children_right.tolist(),value=np.round(t.tree_.value[:,0,0],7).tolist())for t in m.estimators_]
  pred=m.predict(x[hold])-b*q[hold];err=pred-y[hold];base=y[hold]
  # Held day measured separately, all-development fit marked non-holdout.
  name=f'{which}_b{b:.3f}';md=dict(forest=trees,beta=b,features=x.shape[-1],training_width=3.,fit_until=574 if which=='prefix'else 862,conditional='public history + current action Q, sensor lag2')
  (out/(name+'.json')).write_text(json.dumps(md,separators=(',',':')))
  receipts.append(dict(name=name,beta=b,MAE=float(np.mean(abs(err))),bias=float(np.mean(err)),p90=float(np.quantile(abs(err),.90)),p99=float(np.quantile(abs(err),.99)),persistence_MAE=float(np.mean(abs(base))),training_rows=int(mask.sum()),test_rows=int(hold.sum()),holdout=(which=='prefix')))
  print(receipts[-1],flush=True)
(out/'receipt.json').write_text(json.dumps(dict(contrast_beta=beta,contrast_rows=int(m.sum())if isinstance(m,np.ndarray)else int(np.count_nonzero(train&(abs(dq)>.005))),replays=len(rs),metrics=receipts),indent=2))
