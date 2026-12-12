"""Contract an oversized side strip with all tiles full-sized and movable."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from closure import load,side
from pilot import center,half,margin
from refit import checks,refit
from relax import relax
from blocks import fit_blocks,group_labels
from size_swap import soft_fit

GOAL=13.9920
DIL=1+1e-10
G=6e-8

def seed(p,N,lane,at):
    p=p.copy()
    p=center(p,0.,reflect=lane)
    p[:,:2]*=DIL
    h=half(p[:,2,None])
    p[:,:2]-=(p[:,:2]-h).min(axis=0)-G
    w,height=(p[:,:2]+h).max(axis=0)+G
    extra=N-len(p)
    y0=(height-extra-(extra-1)*G)*at+G
    strip=np.array([[w+.5+G,y0+.5+j*(1+G),0.] for j in range(extra)]).reshape(-1,3)
    box=np.array([w+1+2*G,height+2*G])
    return np.r_[p,strip],box,w

def residual(q,L):
    h=half(q[:,2,None])
    i,j=cKDTree(q[:,:2]).query_pairs(1.43,output_type='ndarray').T
    return max(0.,float((h-q[:,:2]).max()),float((q[:,:2]+h-L).max()),
               -float(margin(q[i],q[j]).min(initial=0.)))

def run(job):
    n,p,lane,at,arm=job
    q,W,seam=seed(p,190,lane,at)
    # The donor and entrant strip are already legal, before any solve.
    start_r=residual(q,W)
    assert start_r<1e-10
    labels=group_labels(q,5,45)
    # The interface and added tiles may move individually; blocks only
    # preserve the farther donor neighborhood during the first two steps.
    labels[q[:,0]>(seam-1.6)]=np.arange(len(q))[q[:,0]>(seam-1.6)]+len(q)
    _,labels=np.unique(labels,return_inverse=True)
    records=[]
    for j,u in enumerate((.20,.40,.65,.82,1.)):
        L=W*(1-u)+GOAL*u
        q=center(q,L)
        if arm=='collective' and j<2:
            q=fit_blocks(q,labels,L)
        else:
            q=soft_fit(q,L,np.ones(len(q)))
        records.append(dict(box=L.tolist(),max_violation=residual(q,L)))
    q,o,w=relax(center(q,GOAL),GOAL,1200,.35,.30)
    f=refit(center(q,14.18),14.18,.24)
    row=dict(donor=n,lane=lane,placement=at,arm=arm,start_box=W.tolist(),blocks=len(set(labels)),
             stages=records,final_residual=max(o,w),cert_side=None)
    if f:
        v=checks(f[1])
        if all(r['side'] for r in v.values()):
            row['cert_side']=max(float(r['side']) for r in v.values())
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    p=load(args.baseline)
    start,box,_=seed(np.array([[.5,.5,0.],[.5,1.5001,0.]]),4,0,.4)
    v=checks(start)
    assert residual(start,box)<1e-10 and all(t['side'] and float(t['side'])<2.001 for t in v.values())
    jobs=[(n,p[n],lane,at,arm) for n,lane,at,arm in product((180,182),(0,4),(.15,.80),('collective','free'))]
    with ProcessPoolExecutor(4) as pool:
        out=list(pool.map(run,jobs))
    args.out.write_text(json.dumps(dict(control_v20=v,goal_side=GOAL,cases=out),indent=2)+'\n')

if __name__=='__main__':
    main()
