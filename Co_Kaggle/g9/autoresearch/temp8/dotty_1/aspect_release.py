"""Full-size 318-square rectangular release against same-start direct fits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from autoresearch.common.geometry import save_candidates
from .vacancy_relax import check, optimize, repair_fixed_axis, residual

TARGET=17.9844
STAGES=np.array([.18,.34,.50,.66,.82,.94,1.])

def make_rect(w,h,n,trial,clearance=1.5e-6):
    xy=np.array([(i,j) for j in range(h) for i in range(w)],dtype=float)
    rng=np.random.default_rng(550801+trial)
    drop=w*h-n
    x,y=xy.T
    weights=np.ones(len(x))
    if trial%3==0:
        weights+=18*(abs(x/(w-1)-y/(h-1))<.09)
    elif trial%3==1:
        weights+=20*((x<2)|(x>w-3)|(y<2)|(y>h-3))
    else:
        weights+=18*(abs(x-w//2)<2)
    holes=rng.choice(len(x),drop,replace=False,p=weights/weights.sum())
    points=np.delete(xy,holes,axis=0)*(1+clearance)+.50002
    return np.column_stack((points,np.zeros(n))),np.array([w,h])*(1+clearance)+.0001

def schedule(rect,target,arm):
    end=np.array([target,target])
    if arm=="direct":
        return np.tile(end,(len(STAGES),1))
    if arm=="aspect":
        return rect[None,:]**(1-STAGES[:,None])*end[None,:]**STAGES[:,None]
    if arm=="width_first":
        f=np.column_stack((np.minimum(1,STAGES*1.6),STAGES))
        return rect[None,:]**(1-f)*end[None,:]**f
    raise ValueError(arm)

def run(p,rect,target,arm,seed,steps):
    rand=np.random.default_rng(292803+seed)
    track=[]
    q=p.copy()
    # Matched angle noise and relative position noise by seed and step.
    for j,L in enumerate(schedule(rect,target,arm)):
        q[:,:2]=q[:,:2]*L/rect
        if j==0:
            q+=rand.normal(0,[.007,.007,.012],q.shape)
        q,nit,(loss,peak)=optimize(q,L,steps)
        track.append(dict(box=L.tolist(),loss=loss,peak=peak,nit=nit))
        rect=L
    r,side=repair_fixed_axis(q)
    return r,side,track

def controls():
    p,rect=make_rect(2,2,4,0)
    # This wall-distance test checks separate widths and heights, rather
    # than treating the high y wall as if it were the same as the x wall.
    q=np.array([[.5,2.1,0.]])
    assert residual(q.ravel(),np.array([1.,2.8]))[2]<3e-8
    assert residual(q.ravel(),np.array([1.,2.4]))[2]>.099
    ctl={}
    p[2:,1]+=.15
    for arm in ("aspect","width_first","direct"):
        q,L,track=run(p,rect+[.2,.3],2.02,arm,0,180)
        rows,side=check(q)
        assert rows is not None and side<2.02,(arm,L,side)
        ctl[arm]=side
    return ctl

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--trials",type=int,default=5)
    parser.add_argument("--steps",type=int,default=500)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=controls()
    print(ctl,flush=True)
    for w,h in ((17,19),(16,20)):
        for t in range(args.trials):
            p,rect=make_rect(w,h,318,t)
            _,side=check(p)
            assert side is not None and side<float(rect.max())
            for arm in ("aspect","width_first","direct"):
                q,L,track=run(p,rect,TARGET,arm,t,args.steps)
                row=dict(dims=[w,h],trial=t,arm=arm,start_side=side,lp_side=L,stages=track)
                if L is not None and L<18-1e-7:
                    rows,exact=check(q)
                    row["candidate"]=exact
                    if rows is not None and exact<18-1e-7 and (318 not in offers or exact<offers[318][0]):
                        offers[318]=(exact,rows)
                records.append(row)
                print(w,h,t,arm,track[-1]["loss"],L,row.get("candidate"),flush=True)
    comparison=[]
    for t in range(args.trials):
        p,rect=make_rect(18,18,318,t)
        q,L,track=run(p,rect,TARGET,"direct",t,args.steps)
        row=dict(trial=t,lp_side=L,stages=track)
        if L is not None and L<18-1e-7:
            rows,side=check(q)
            row["candidate"]=side
            if rows is not None and side<18-1e-7 and (318 not in offers or side<offers[318][0]):
                offers[318]=(side,rows)
        comparison.append(row)
    receipt=dict(direct_square_comparison=comparison,
                 input_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                 controls=ctl,n=318,goal=TARGET,steps=args.steps,runs=records,
                 offers={n:o[0] for n,o in offers.items()})
    save_candidates(args.out/"offers.csv",{n:o[1] for n,o in offers.items()})
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    main()
