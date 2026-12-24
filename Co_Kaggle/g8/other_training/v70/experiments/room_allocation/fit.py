"""Fit a shared room event classifier with nested scenario-only train/test separation.
Deployment is NumPy only. Input: V68 empirical innovations aligned to a public
aggregate departure. Per-zone occupancy from simulator serves as training labels only.
"""
import json,sys,glob
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from room_features import departure_event_features
def extracted(path,offset=-2):
 d=np.load(path);f=d['f'];y=d['y'];z=f[:,0,0];cs=y.sum(axis=1)
 if not np.allclose(z[3:-3],cs[3+offset:-3+offset]):raise ValueError(('aggregate vs score label alignment',np.max(abs(z[3:-3]-cs[3+offset:-3+offset]))))
 out=[]
 for t in range(2,len(f)-3):
  dc=round(z[t-1]-z[t])
  if dc<=0 or not z[t]>0 or not f[t,0,2]:continue
  # Fit each room's probability of a loss of occupancy; one example per actual drop.
  dy=y[t-1+offset]-y[t+offset]
  if not np.all(dy>=0) or not np.isclose(dy.sum(),dc):continue
  x=departure_event_features(f[t-1:t+4]);out.append((x,dy,dc))
 return out
def fit(groups):
 x=np.vstack([q[0] for q in groups]);y=np.concatenate([q[1] for q in groups])>0
 weights=np.concatenate([np.ones(len(q[1]))/len(q[1]) for q in groups])
 m=GradientBoostingClassifier(n_estimators=24,learning_rate=.18,max_depth=2,min_samples_leaf=24,random_state=0)
 m.fit(x,y,sample_weight=weights); return m
def score(m,groups):
 x=np.vstack([q[0] for q in groups]);y=np.concatenate([q[1] for q in groups])>0
 s=m.predict_proba(x)[:,1]; hit=tot=above=prec=exact=0;z=0
 for a,dy,dc in groups:
  v=s[z:z+len(dy)];z+=len(dy);top=np.argsort(-v)[:dc];hit+=np.minimum(1,dy[top]).sum();tot+=dc
  above+=(v>.95).sum();prec+=dy[v>.95].sum();exact+=np.all(dy[top]==1)
 return dict(events=len(groups),drops=tot,top_recall=hit/tot,exact=exact,auc=roc_auc_score(y,s),ap=average_precision_score(y,s),threshold95=above,correct95=prec)
def export(m):
 b=float(m._raw_predict_init(np.array([[0]*m.n_features_in_]))[0,0]); trees=[]
 for arr in m.estimators_:
  t=arr[0].tree_;trees.append([t.children_left.tolist(),t.children_right.tolist(),t.feature.tolist(),t.threshold.tolist(),(t.value[:,0,0]*m.learning_rate).tolist()])
 return dict(base=b,trees=trees)
if __name__=='__main__':
 G={p:extracted(p) for p in sys.argv[1:]}
 print([(p,len(e)) for p,e in G.items()])
 for p,e in G.items():
  train=[q for k,qs in G.items() if p!=k for q in qs];m=fit(train);print('excluded',p,score(m,e))
 m=fit([q for qs in G.values() for q in qs]);Path('event_model.json').write_text(json.dumps(export(m),separators=(',',':')))
