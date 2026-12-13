"""Continuous row filling of the exact complement of tilted wall bands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from pilot import half
from refit import checks
from two_strips import construct,dimension,strip

GAP=4e-8
PITCH=1.+1e-7

def blocked(p,ys):
    t=p[:,2]
    angle=np.stack([np.zeros(len(p)),np.full(len(p),np.pi/2),t,t+np.pi/2],axis=1)
    c,s=np.cos(angle),np.sin(angle)
    h=half(angle)+half(t[:,None]-angle)+GAP
    live=np.abs(c)>1e-12
    dy=ys[:,None,None]-p[None,:,None,1]
    d=dy*s
    xa=(-h-d)/np.where(live,c,1)
    xb=(h-d)/np.where(live,c,1)
    lo=np.where(live,np.minimum(xa,xb),-np.inf).max(axis=-1)+p[:,0]
    hi=np.where(live,np.maximum(xa,xb),np.inf).min(axis=-1)+p[:,0]
    good=(live|(abs(d)<h)).all(axis=-1)
    return lo,np.where(good,hi,-np.inf)

def fill(L,p,phase):
    ys=.5+GAP+phase+PITCH*np.arange(int(L)+1)
    ys=ys[ys<=L-.5-GAP]
    if len(p):
        lo,hi=blocked(p,ys)
    else:
        lo=hi=np.empty((len(ys),0))
    left,right=.5+GAP,L-.5-GAP
    coords=[]
    for y,ls,hs in zip(ys,lo,hi):
        cursor=left
        valid=(ls<=hs)&(hs>=left)&(ls<=right)
        for k in np.flatnonzero(valid)[np.argsort(ls[valid])]:
            if hs[k]<cursor:
                continue
            if ls[k]>cursor:
                n=max(0,1+int(np.floor((min(ls[k],right)-cursor)/PITCH)))
                coords.extend((cursor+i*PITCH,y,0.) for i in range(n))
                cursor+=PITCH*n
            cursor=max(cursor,hs[k])
            if cursor>right:
                break
        if cursor<=right:
            n=1+int(np.floor((right-cursor)/PITCH))
            coords.extend((cursor+i*PITCH,y,0.) for i in range(n))
    return np.array(coords).reshape(-1,3)

def seed(L,params):
    mv,tv,mh,th=params
    w=dimension(mv,tv)
    q=strip(mv,tv,L,True)
    q=np.c_[L-q[:,1],q[:,0],q[:,2]+np.pi/2]
    r=strip(mh,th,L-w,True)
    return q,r

def explore(job):
    L,params,trim=job
    q,r=seed(L,params)
    fixed=np.r_[q,r]
    control=len(construct(L,params))
    if trim and len(r)>trim:
        # Keep the least protruding sites at the end of the bottom band.
        idx=np.argsort(r[:,0])[:-trim]
        fixed=np.r_[q,r[idx]]
    best=(-1,None)
    phase=np.unique(np.r_[np.linspace(0,PITCH,24,endpoint=False),
                     (dimension(params[2],params[3])-GAP)%PITCH])
    for off in phase:
        p=fill(L,fixed,float(off))
        if len(p)>best[0]:
            best=(len(p),float(off))
    n,off=best
    witness=np.r_[fixed,fill(L,fixed,off)]
    return dict(params=params,trim=trim,fixed=len(fixed),rect_control=control,
                count=len(witness),phase=off),witness

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    side=3.0001
    control=np.array([[.50001,.5+GAP,0.],[2.50002,.5+GAP+2*PITCH,0.]])
    q=np.r_[control,fill(side,control,0.)]
    assert len(q)==9
    v=checks(q)
    assert all(t['reason']=='ok' for t in v.values())
    result=[]
    with ProcessPoolExecutor(4) as pool:
        for report in json.loads(args.input.read_text())['report']:
            L=report['side']
            default=tuple(report['opts'])
            specs=[default,(0,0.,0,0.)]
            specs.extend((mv,tv,mh,th) for (mv,tv),(mh,th) in product(
                ((0,0.),(4,.2),(6,.27),(8,.18),(9,.27)),
                ((4,.26),(6,.26),(8,.18),(8,.29),(10,.18),(10,.26),(12,.22),(14,.26)))
                if dimension(mv,tv)<L and dimension(mh,th)<L)
            jobs=[(L,s,k) for s,k in product(dict.fromkeys(specs),(0,1,2))]
            best_count=-1
            gain=-1000
            cases=[]
            for row,poses in pool.map(explore,jobs):
                cases.append(row)
                increment=row['count']-row['rect_control']
                if increment>gain:
                    gain,gain_row,gain_poses=increment,row,poses
                if row['count']>best_count:
                    best_count,best_row,best_poses=row['count'],row,poses
            proof=checks(best_poses)
            assert all(t['side'] is not None and float(t['side'])<=L for t in proof.values())
            gain_proof=checks(gain_poses)
            assert all(t['side'] is not None and float(t['side'])<=L for t in gain_proof.values())
            result.append(dict(side=L,count=best_count,best=best_row,v20=proof,
                               rectangle_best=report['count'],runs=len(cases),
                               improving_specimens=sum(r['count']>r['rect_control'] for r in cases),
                               largest_gain=gain,gain_witness=gain_row,gain_v20=gain_proof))
    args.out.write_text(json.dumps(dict(control_v20=v,results=result),indent=2)+'\n')

if __name__=='__main__':
    main()
