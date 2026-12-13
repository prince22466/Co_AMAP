"""Transfer a donor's spatial bearing field to a near-grid 219-tile start."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from closure import load
from pilot import center
from refit import checks,refit
from relax import relax

GOAL=14.990

def grid(k):
    return np.array([(x+.5,y+.5,0.) for x,y in product(range(k),repeat=2)])

def seed(p,key,mode):
    p=center(p,15.)
    g=grid(15)
    dist=np.linalg.norm(p[:,None,:2]-g[None,:,:2],axis=2)
    a,b=linear_sum_assignment(dist**2)
    u=np.setdiff1d(np.arange(len(g)),b)
    rng=np.random.default_rng(key+319)
    # Omit six unmatched cells, with a matched deterministic spread
    # across variants of the transferred bearing field.
    spare=np.sort(rng.choice(u,6,replace=False))
    q=np.delete(g,spare,axis=0)
    idx=b-np.searchsorted(spare,b)
    q[idx,:2]=.50*g[b,:2]+.50*p[a,:2]
    ax=(p[a,2]+np.pi/4)%(np.pi/2)-np.pi/4
    jitter=rng.normal(0,.006,q[:,:2].shape)
    q[idx,2]=.65*ax if mode=='field' else (.65*rng.permutation(ax) if mode=='permute' else 0.)
    q[:,:2]+=jitter
    return q

def work(job):
    n,p,i,mode=job
    q=seed(p,i,mode)
    initial=np.sqrt(np.mean(q[:,2]**2))
    track=[]
    for j,L in enumerate((15.05,15.015,GOAL)):
        h={k:a for k,a in enumerate(q[:,2]) if abs(a)>.015} if j==0 else None
        q,o,w=relax(center(q,L),L,1000,.37,.45,angle_hold=h)
        track.append(dict(side=L,residual=max(o,w),rms_angle=float(np.sqrt(np.mean(q[:,2]**2)))))
    fit=refit(center(q,15.08),15.08,.18)
    record=dict(donor=n,seed=i,mode=mode,initial_rms=float(initial),stages=track,exact=None)
    if fit is not None:
        v=checks(fit[1])
        if all(t['side'] is not None for t in v.values()):
            record['exact']=max(float(t['side']) for t in v.values())
    return record

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    p=load(args.baseline)
    control=np.array([(x*1.01+.5,y*1.01+.5,0.) for x,y in product(range(3),repeat=2)])
    q,_,_=relax(center(control,3.01),3.01,500,.2,.08)
    f=refit(center(q,3.01),3.01,.10)
    v=checks(f[1])
    assert all(t['side'] is not None and float(t['side'])<3.000001 for t in v.values())
    a,b,c=(seed(p[210],3,m) for m in ('field','permute','zero'))
    assert np.array_equal(a[:,:2],b[:,:2]) and np.array_equal(b[:,:2],c[:,:2])
    assert np.allclose(np.sort(a[:,2]),np.sort(b[:,2]))
    jobs=[(n,p[n],i,mode) for n,i,mode in product((210,211),range(5),('field','permute','zero'))]
    with ProcessPoolExecutor(5) as pool:
        out=list(pool.map(work,jobs))
    args.out.write_text(json.dumps(dict(control_v20=v,goal_side=GOAL,cases=out),indent=2)+'\n')

if __name__=='__main__':
    main()
