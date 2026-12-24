"""Frozen memory-based calibration; compare with incumbent and sample-specific hindsight.
No true baseline outcomes appear in inference features. Matched-case counts, not iid tests.
"""
from pathlib import Path
import numpy as np,json
from collections import Counter,defaultdict
w=Path(__file__).parent
def read(group):
    rows=[]
    for f in group:
        d=json.loads((w/f/'results.json').read_text())
        for r in d['pairs']:
            b,a,c=r['base'],r['alternative'],r['context'];family='sat' if r['inc_label'].startswith('sat_') else 'other';direct=1 if a[0]>b[0] else -1
            mixed=r['mixed_load'];delta=np.array(r['delta_48'][:3]);delta10=np.array(r['delta_10'][:3])
            # Training labels are proportions of the stock 4h score (different workloads);
            # baseline outcome used for *labels only*, never for deployment/neighbor queries.
            y=delta/max(1e-12,sum(r['baseline_48'][:3])); den10=max(1e-12,sum(r['baseline_10'][:3]))
            # Project requested supply to actual mixed/coil outlet using legal command+return and outdoor.
            eff0=min(b[0], b[1]*c[1]+(1-b[1])*c[0]); eff1=min(a[0],a[1]*c[1]+(1-a[1])*c[0])
            x=np.clip(np.array([(c[0]-290)/10,c[3]/2,c[4]/.1,
                      np.log1p(r['cool_demand'])/.7,
                      (a[0]-b[0])/3,(eff1-eff0)/3,
                      np.log(max(.1,a[3])/max(.1,b[3]))/.5]),-8,8)
            rows.append(dict(case=f,scenario=d['case'],layout=d['case'].split('/')[0],tick=r['tick'],family=family,load='mixed' if mixed else 'cool-only',inc=r['inc_label'],alt=r['alt_label'],direct=direct,x=x.tolist(),y=y.tolist(),y10=(delta10/den10).tolist(),cold=r['delta_48'][3],hot=r['delta_48'][4],coiled=abs(eff1-eff0)>.01))
    return rows
def good(v):return v[0]<-1e-12 and v[1]<-1e-12 and v[2]<=1e-12
def summarize(rows):
    if not rows:return dict(n=0)
    return dict(n=len(rows),pass_50m=sum(good(r['y10']) for r in rows),joint_4h=sum(good(r['y']) for r in rows),material_joint_4h=sum(good(r['y']) and sum(r['y'])<=-.001 for r in rows),pass_flip=sum(good(r['y10'])!=good(r['y']) for r in rows),total_improves=sum(sum(r['y'])<0 for r in rows),max_joint_saving_pct=max([0]+[-100*sum(r['y']) for r in rows if good(r['y'])]),median_joint_saving_pct=(float(np.median([-100*sum(r['y']) for r in rows if good(r['y'])])) if any(good(r['y']) for r in rows) else None))
def run(train,hold):
    rows=[]
    for r in hold:
        pool=[]
        for t in train:
            # Three predeclared strata; no borrowed certainty across dissimilar actions.
            if (r['family'],r['load'],r['direct'])!=(t['family'],t['load'],t['direct']): continue
            d=float(np.sqrt(np.mean((np.array(r['x'])-np.array(t['x']))**2)))
            if d<=1.4:pool.append((d,t))
        pool.sort(key=lambda t:t[0]);pool=pool[:5]
        support=len(pool)>=3 and len(set(t['layout'] for _,t in pool))>=2
        y=np.array([t['y'] for _,t in pool])
        # Only act if all close analogues agreed directionally and their median cleared materiality.
        adv=bool(support and all(good(v) for v in y) and np.median(y.sum(1))<=-.001)
        # Naive mean is diagnostic only; not a confidence bound.
        mean=bool(support and good(np.mean(y,axis=0)))
        rows.append(dict(**r,support=support,neighbors=len(pool),accept=adv,mean=mean))
    return rows
train=read(('cdev1','cdev2','cdev4','cdev7'));hold=read(('chold5s','chold5p','chold8a','chold8d'));pred=run(train,hold)
def split(rows,keys):
    b=defaultdict(list)
    for r in rows:b[','.join(str(r[k]) for k in keys)].append(r)
    return {k:summarize(v) for k,v in sorted(b.items())}
out=dict(train=summarize(train),heldout=summarize(hold),all=summarize(train+hold),heldout_supported=summarize([r for r in pred if r['support']]),heldout_naive_pred=summarize([r for r in pred if r['mean']]),heldout_safe_pred=summarize([r for r in pred if r['accept']]),all_strata=split(train+hold,('family','load','direct')),heldout_strata=split(hold,('family','load','direct')),cases=split(train+hold,('case',)),rows=dict(training=train,hold=pred));(w/'cooling_readout.json').write_text(json.dumps(out,indent=2,allow_nan=False))
for k,v in out.items():
    if k!='rows': print(k,v)
