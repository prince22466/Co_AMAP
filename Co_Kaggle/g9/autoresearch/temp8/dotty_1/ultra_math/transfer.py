"""Certify independently generated 28-square orbit release, refine it, and perform one held-out n=40 transfer."""
import json, io, math, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from autoresearch.common.geometry import bounds,side,save_candidates,groups
from autoresearch.common.score_official import verify
from ..contact_slope import normalize,solve
from ..vacancy_relax import repair_fixed_axis, repair_uniform,check
from .orbit28 import expand,optimize
S=Path(__file__).parent
def gate(n,rows,filename):
    f=S/filename;save_candidates(f,{n:rows})
    raw=dict(groups(f))[n]; df=pd.read_csv(f)
    re=pd.read_csv(io.StringIO(df.to_csv(index=False)),dtype=str)
    rr=list(map(tuple,re[['x','y','angle']].to_numpy()))
    rr2=[[str(float(v)) for v in x] for x in raw]
    return dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),direct=verify((n,raw)),python_float=verify((n,rr2)),pandas_default=verify((n,rr)))
def quarters(k,t):
    L=max(2*t,t+1+k/math.sqrt(2),k*math.sqrt(2))
    inner=np.array([[ (i-j)/math.sqrt(2),(i+j-k+1)/math.sqrt(2),math.pi/4] for i in range(k) for j in range(k)])
    corner=np.array([[L/2-x-.5,L/2-y-.5,0.] for x in range(t) for y in range(t-x)])
    return np.array([q for q in np.r_[inner,corner] if q[0]>1e-12 and q[1]>-1e-12]),L
def refine28():
    data=json.loads((S/'orbit28.json').read_text())
    rows=data['best'][1]['rows']
    res={'original':gate(28,rows,'witness_28.csv')}
    p,l=normalize(np.array(rows,float))
    sequence=[]
    for i in range(5):
        q,L,stats=solve(p.copy(),l,True,80)
        rows1,s1=check(q)
        sequence.append([s1,stats])
        if s1 is not None and s1<data['best'][0]:
            data['best'][0]=s1;rows=rows1
        if not stats['steps_accepted']:break
        p,l=q,L
    res['lp_refinement']=sequence
    res['refined']=gate(28,rows,'witness_28_polished.csv')
    print(json.dumps(res),flush=True);return res

def transfer40(trials):
    raw,L=quarters(4,3); assert len(raw)==10
    q=expand(raw,4); seed,_=repair_uniform(q)
    r,Lcontrol=check(seed); initial=gate(40,r,'control_40.csv')
    rng=np.random.default_rng(41340)
    best=(Lcontrol,r); rec=[]
    for t in range(trials):
        a=(.008,.05,.15,.4,.7)[(t//2)%5]
        start=raw+rng.normal(0,a,raw.shape)
        if t%7 in (5,6):
            i=rng.integers(len(start));start[i,:2]=rng.uniform(.1,2.9,2);start[i,2]=rng.uniform(0,np.pi/2)
        q4,f4=optimize(start,4,L-.010,450)
        p4=expand(q4,4)
        q2,f2=optimize(p4[:20]+rng.normal(0,.015,(20,3)),2,L-.004,500)
        p2=expand(q2,2)
        q1,f1=optimize(p2+rng.normal(0,.003,(40,3)),1,L-.0005,550)
        choices=[]
        for tag,p in [('c4',p4),('c2',p2),('free',q1)]:
            p=p.copy();p[:,:2]+=L/2
            q,s=repair_fixed_axis(p)
            if s:choices.append((s,tag,q))
        if not choices:continue
        s,stage,q=min(choices,key=lambda item:item[0]);rec.append(dict(t=t,side=s,stage=stage))
        if s<best[0]:
            r,sc=check(q)
            if sc is not None and sc<best[0]:best=(sc,r);print('n40',sc,stage,t,flush=True)
    req=dict(initial=initial,trials=trials,records=rec,best=gate(40,best[1],'witness_40.csv'))
    print('transfer',req['best'],flush=True)
    return req
if __name__=='__main__':
    r={'size28':refine28()}
    (S/'three_parser.json').write_text(json.dumps(r,indent=2))
    r['size40']=transfer40(40);(S/'three_parser.json').write_text(json.dumps(r,indent=2))
