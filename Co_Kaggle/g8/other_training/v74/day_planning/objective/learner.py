"""LOCO policy-choice experiment, not observational action-effect extrapolation."""
from pathlib import Path
import numpy as np,json
def ridge(X,Y,q):
 m=X.mean(0);s=X.std(0);s[s<1e-8]=1.;Z=(X-m)/s;mu=Y.mean(0)
 return (q-m)/s@np.linalg.solve(Z.T@Z+np.eye(Z.shape[1]),Z.T@(Y-mu))+mu
def evaluate(summary,index):
 meta={r['scenario']['id']:r['scenario']['climate'] for r in index['records']}
 rows=[]
 for c in summary['cases']:
    q=json.loads((Path('dose')/(c['case']+'.json')).read_bytes());x=q['dose_context']
    df=np.array(c['segments']['full']['delta'])/c['segments']['full']['steps']
    safe=bool(c['strict'])
    rows.append((meta[c['case']],x,df,safe,c['segments']['full']['changed']>0,c['case']))
 results=[]
 for climate in sorted(set(r[0] for r in rows)):
    train=[r for r in rows if r[0]!=climate and r[1] is not None and r[4]]
    test=[r for r in rows if r[0]==climate]
    nt=len(train);ns=sum(r[3] for r in train);good=(nt>=6 and len(set(r[0] for r in train))>=2 and ns>=2)
    if not good:
      results.append(dict(heldout_climate=climate,train_active_pairs=nt,train_safe_beneficial=ns,test_cases=len(test),issued=0,reason='insufficient non-noop paired support / safe positive examples'));continue
    X=np.stack([r[1] for r in train]);Y=np.stack([r[2] for r in train]);err=[]
    for i in range(len(X)):
        m=np.arange(len(X))!=i;err.append(abs(ridge(X[m],Y[m],X[i])-Y[i]))
    rad=np.max(err,axis=0);issues=0;d=np.zeros(4)
    for _,x,y,safe,changed,case in test:
        if x is None:continue
        mu=ridge(X,Y,x);scales=X.std(0);scales[scales<1e-8]=1
        neighbor=int(np.argmin(np.sum(((X-x)/scales)**2,axis=1)))
        if np.all(mu+rad<=0) and train[neighbor][3]:
            issues+=1;d+=y
    results.append(dict(heldout_climate=climate,train_active_pairs=nt,train_safe_beneficial=ns,test_cases=len(test),issued=issues,total_paired_delta=d.tolist()))
 return dict(scope='unit=known-FIT intervention branch, not individual ticks; three whole-climate diagnostic folds within FIT; no independent test or weights promoted',folds=results)
if __name__=='__main__':
 import sys
 p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('dose-summary.json');i=Path(sys.argv[2]) if len(sys.argv)>2 else Path('training_data_index.json')
 z=evaluate(json.loads(p.read_bytes()),json.loads(i.read_bytes()));Path('dose-learner.json').write_text(json.dumps(z,indent=2)+'\n');print(z)
