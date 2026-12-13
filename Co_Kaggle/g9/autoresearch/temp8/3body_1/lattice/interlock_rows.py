"""Generate one oblique row domain; refill the exact complement at a second bearing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from oblique_split import plane_bounds,rows,G
from stair_fill import blocked
from refit import checks

PITCH=1.+1e-7
PHASES=np.linspace(0.,1.,24,endpoint=False)

def local_rows(L,t,q,emit=False):
    a,b=plane_bounds(L,t,0.,0.,1,False)
    lim=int(np.ceil(L/np.sqrt(2)))+2
    v=PITCH*(PHASES[:,None]+np.arange(-lim,lim+1)).reshape(-1)
    minx=np.full(len(v),-np.inf)
    maxx=np.full(len(v),np.inf)
    for (x,y),z in zip(a,b):
        if abs(x)<=1e-13:
            maxx=np.where(y*v<=z,maxx,-np.inf)
        elif x>0:
            maxx=np.minimum(maxx,(z-y*v)/x)
        else:
            minx=np.maximum(minx,(z-y*v)/x)
    c,s=np.cos(t),np.sin(t)
    R=np.array([[c,-s],[s,c]])
    fixed=np.c_[(q[:,:2]-L/2)@R,q[:,2]-t]
    lower,upper=blocked(fixed,v)
    coords=[]
    for y,x0,x1,lo,hi in zip(v,minx,maxx,lower,upper):
        row=[]
        if x0<=x1:
            ok=(lo<=hi)&(lo<=x1)&(hi>=x0)
            for k in np.flatnonzero(ok)[np.argsort(lo[ok])]:
                if hi[k]<x0:
                    continue
                if lo[k]>x0:
                    n=1+int(np.floor((min(lo[k],x1)-x0)/PITCH))
                    row.extend(x0+PITCH*np.arange(n))
                    x0+=n*PITCH
                x0=max(x0,hi[k])
                if x0>x1:
                    break
            if x0<=x1:
                row.extend(x0+PITCH*np.arange(1+int(np.floor((x1-x0)/PITCH))))
        coords.append([(xx,y) for xx in row])
    count=np.asarray([len(x) for x in coords]).reshape(len(PHASES),-1).sum(axis=1)
    k=int(count.argmax())
    if not emit:
        return int(count[k]),float(PHASES[k])
    num=len(v)//len(PHASES)
    p=np.asarray([pt for row in coords[k*num:(k+1)*num] for pt in row]).reshape(-1,2)
    return np.c_[p@R.T+L/2,np.full(len(p),t)]

def start(L,phi,cut,t,sgn):
    _,p=rows(L,t,phi,cut,sgn,PHASES)
    return rows(L,t,phi,cut,sgn,[p],True,True)

def explore(job):
    L,phi,offset,t,sgn=job
    cut=L/2*(np.cos(phi)+np.sin(phi))*offset
    left=start(L,phi,cut,t,sgn)
    bearings=np.unique(np.r_[t,0.,np.linspace(-.46,.46,13)])
    grid=[]
    for angle in bearings:
        flat,_=rows(L,angle,phi,cut,-sgn,PHASES)
        jag,phase=local_rows(L,angle,left)
        grid.append((float(angle),len(left)+flat,len(left)+jag,phase))
    best=max(grid,key=lambda r:r[2])
    gain=max(grid,key=lambda r:r[2]-r[1])
    mixed=max((r for r in grid if abs(r[0]-t)>1e-10),key=lambda r:r[2])
    rec=dict(phi=phi,offset=offset,t=t,sgn=sgn,fixed=len(left),best=best,gain=gain,mixed=mixed,flat=max(r[1] for r in grid))
    return rec

def witness(L,r,label):
    cut=L/2*(np.cos(r["phi"])+np.sin(r["phi"]))*r["offset"]
    p=start(L,r["phi"],cut,r["t"],r["sgn"])
    ang,k,N,phase=r[label]
    q=np.r_[p,local_rows(L,ang,p,True)]
    v=checks(q)
    assert len(q)==N and all(t['side'] and float(t['side'])<=L for t in v.values())
    return v

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    L=3.0501
    q=np.array([[1.52505,1.52505,0.]])
    fill=local_rows(L,0.,q,True)
    proof=checks(np.r_[q,fill])
    assert len(fill)==8 and all(t['reason']=='ok' for t in proof.values())
    allres=[]
    with ProcessPoolExecutor(4) as pool:
        for L in (13.9920,14.990,17.9844):
            jobs=[(L,float(a),d,t,s) for a,d,t,s in product(
                  np.linspace(.10,np.pi/4,4),
                  (0.,.26,.55),(-.28,-.16,.0,.16,.28),(1,-1))]
            trials=list(pool.map(explore,jobs))
            m=max(trials,key=lambda r:r["best"][2])
            g=max(trials,key=lambda r:r["gain"][2]-r["gain"][1])
            checks0=witness(L,m,"best")
            checks1=witness(L,g,"gain")
            mix=max(trials,key=lambda r:r["mixed"][2])
            mixed_v20=witness(L,mix,"mixed")
            allres.append(dict(L=L,sampled_seeds=len(jobs),best=m,max_matched_gain=g,
                               record_plain=max(r["flat"] for r in trials),best_mixed=mix,v20_mixed=mixed_v20,
                               v20_best=checks0,v20_gain=checks1,
                               cases_with_gain=sum(r["gain"][2]>r["gain"][1] for r in trials)))
    p.write_text(json.dumps(dict(control_v20=proof,results=allres),indent=2)+'\n')

if __name__=='__main__':
    main()
