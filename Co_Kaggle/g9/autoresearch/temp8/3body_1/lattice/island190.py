"""Generate an interior rotated island; fill its exact outside complement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from pilot import half
from refit import checks
from stair_fill import fill, PITCH, GAP

L=13.9920
SHIFTS=((0.,0.),(.12,0.),(.25,0.),(.25,.25),(.48,.12))
PHASES=np.linspace(0,PITCH,23,endpoint=False)

def make(L,w,h,t,x,y):
    p=np.array(list(product(np.arange(w)-(w-1)/2,np.arange(h)-(h-1)/2)))*PITCH
    c,s=np.cos(t),np.sin(t)
    p=p@np.array([[c,s],[-s,c]])+[L/2+x,L/2+y]
    if np.any(np.abs(p-L/2)+half(t)>L/2-GAP):
        return None
    return np.c_[p,np.full(len(p),t)]

def work(spec):
    w,h,t=spec
    rectangles=[]
    best=(-1,None,None)
    zero=-1
    for x,y in SHIFTS:
        q=make(L,w,h,t,x,y)
        if q is None:
            continue
        M=len(q)
        low=float((q[:,1]-half(t)).min())
        high=float((q[:,1]+half(t)).max())
        phases=np.r_[PHASES,(low-GAP-.5)%PITCH,(high+GAP+.5)%PITCH]
        for y_phase in phases:
            r=fill(L,q,float(y_phase))
            if x==0. and y==0.:
                zero=max(zero,M+len(r))
            if M+len(r)>best[0]:
                best=M+len(r),(x,y,float(y_phase)),np.r_[q,r]
        rectangles.append(len(phases))
    return dict(shape=[w,h],angle=t,trials=sum(rectangles),count=best[0],centered=zero,
                best_params=best[1]),best[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    # Positive tilted island control: one axis square on either side of a
    # rotated obstacle is legal while the blocked middle slot is excluded.
    s=5.0001
    island=make(s,1,1,np.pi/4,0.,0.)
    q=np.r_[island,fill(s,island,0.)]
    assert len(q)>1
    ctrl=checks(q)
    assert all(v['reason']=='ok' for v in ctrl.values())
    shapes=[(w,h) for w,h in product((4,6,8,10,12),repeat=2) if h<=w]
    specs=list(product(shapes,np.deg2rad(np.arange(0.,46.,5.))))
    jobs=[(w,h,float(t)) for (w,h),t in specs]
    best=(-1,None,None)
    rows=[]
    with ProcessPoolExecutor(5) as pool:
        for record,q in pool.map(work,jobs):
            rows.append(record)
            if record['count']>best[0]:
                best=(record['count'],record,q)
    mixed=max((r for r in rows if r['angle']>0.),key=lambda r:r['count'])
    _,mq=work((*mixed['shape'],mixed['angle']))
    proofs=[checks(q) for q in (best[2],mq)]
    assert all(v['side'] and float(v['side'])<=L for pp in proofs for v in pp.values())
    p.write_text(json.dumps(dict(L=L,target=190,control_v20=ctrl,
                                best=best[1],best_mixed=mixed,v20=proofs,rows=rows),indent=2)+'\n')

if __name__=='__main__':
    main()
