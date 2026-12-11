"""Reseat strained full-size squares at a fixed target before global repair."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from .vacancy_relax import check, control, optimize, repair_fixed_axis, residual

PAD = 2e-8

def pair_gaps(xy, a, other_xy, other_a):
    """Broadcast square-pair SAT gap; positive is separated."""
    d = xy[...,None,:]-other_xy
    c,s = np.cos(a)[...,None],np.sin(a)[...,None]
    C,S = np.cos(other_a),np.sin(other_a)
    x,y = d[...,0],d[...,1]
    dist = np.maximum.reduce((abs(x*c+y*s),abs(-x*s+y*c),
                             abs(x*C+y*S),abs(-x*S+y*C)))
    ang = a[...,None]-other_a
    return dist-.5*(1+abs(np.cos(ang))+abs(np.sin(ang)))-PAD

def pressures(p, L):
    xy,a = p[:,:2],p[:,2]
    g = pair_gaps(xy,a,xy,a)
    np.fill_diagonal(g,0.)
    h = .5*(abs(np.cos(a))+abs(np.sin(a)))+PAD
    wall = np.maximum(0.,h[:,None]-np.minimum(xy,L-xy))
    return np.square(np.minimum(g,0)).sum(axis=1)+np.square(wall).sum(axis=1)

def candidates(L, rng, count):
    a = rng.uniform(-np.pi/4,np.pi/4,count)
    a[::3]=0.
    h = .5*(abs(np.sin(a))+abs(np.cos(a)))+PAD
    xy = h[:,None]+(L-2*h[:,None])*rng.random((count,2))
    # Equal weight in bulk, along each wall and at all four corners.
    for j in range(2):
        cut=np.arange(count)%5
        xy[cut==1+j,j]=h[cut==1+j]
        xy[cut==3+j,j]=L-h[cut==3+j]
    xy[1::17,0]=h[1::17]
    xy[1::17,1]=h[1::17]
    xy[3::19,0]=L-h[3::19]
    xy[3::19,1]=h[3::19]
    xy[5::23,0]=h[5::23]
    xy[5::23,1]=L-h[5::23]
    xy[7::29,0]=L-h[7::29]
    xy[7::29,1]=L-h[7::29]
    return np.column_stack((xy,a))

def reseat(p,L,idx,rng):
    other=np.delete(p,idx,axis=0)
    z=candidates(L,rng,384)
    g=pair_gaps(z[:,:2],z[:,2],other[:,:2],other[:,2])
    loss=np.square(np.minimum(g,0)).sum(axis=1)
    # Choose from best eight so the walk can enter more than one basin.
    order=np.argsort(loss,kind="stable")
    q=p.copy()
    q[idx]=z[order[rng.integers(8)]]
    return q

def seed(n,L,rng):
    m=int(L)
    x=np.arange(m)+(L-m+1)/2.
    xy=np.array(np.meshgrid(x,x)).reshape(2,-1).T
    p=np.column_stack((xy,np.zeros(len(xy))))
    while len(p)<n:
        z=candidates(L,rng,160)
        loss=np.square(np.minimum(pair_gaps(z[:,:2],z[:,2],p[:,:2],p[:,2]),0)).sum(axis=1)
        p=np.vstack((p,z[np.argsort(loss)[rng.integers(8)]]))
    return p

def run(p,L,rng,arm,jumps,steps):
    p,_,(loss,peak)=optimize(p,L,steps)
    best=p.copy()
    best_loss=loss
    best_peak=peak
    initial=loss
    for t in range(jumps):
        if arm=="ranked":
            j=int(np.argsort(pressures(p,L))[-rng.integers(1,9)])
            q=reseat(p,L,j,rng)
        elif arm=="random":
            q=reseat(p,L,rng.integers(len(p)),rng)
        else:
            q=p+rng.normal(0,.022,p.shape)
        q,_,(new_loss,new_peak)=optimize(q,L,steps)
        heat=max(1e-5,initial*.035)*(.96**t)
        if new_loss<=loss or rng.random()<np.exp(np.clip((loss-new_loss)/heat,-1000,0)):
            p,loss=q,new_loss
        if new_loss<best_loss:
            best,best_loss,best_peak=q.copy(),new_loss,new_peak
    q,lp=repair_fixed_axis(best)
    side=None
    rows=None
    if lp is not None and lp < np.ceil(L)-1e-7:
        rows,side=check(q)
    report=dict(initial_loss=initial,best_loss=best_loss,best_peak=best_peak,lp_side=lp)
    if side is not None:
        report.update(verified_side=side,rows=rows)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--jumps",type=int,default=18)
    args=parser.parse_args()
    ctl=control(args.baseline,np.random.default_rng(885))
    # Cross-check pair scores against the solver's separate SAT implementation.
    rng=np.random.default_rng(952)
    probe=seed(18,4.90,rng)
    f,_,_=residual(probe.ravel(),4.9)
    assert abs(pressures(probe,4.9).sum()/2-f)<1e-10
    result={"control":ctl,"input_sha256":hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
            "steps_per_jump":230,"jumps":args.jumps,"records":[]}
    for n,L in ((58,7.98),(75,8.962),(94,9.98)):
        for t in range(args.trials):
            p=seed(n,L,np.random.default_rng(77915+t))
            for arm in ("ranked","random","jitter"):
                r=run(p,L,np.random.default_rng(1098+t),arm,args.jumps,230)
                result["records"].append(dict(n=n,L=L,trial=t,arm=arm,**r))
                print(n,t,arm,r["best_loss"],r["lp_side"],r.get("verified_side"),flush=True)
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
