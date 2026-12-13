"""One sealed n67 transfer pilot of the passed polygon-flux calibration."""
import argparse, csv, hashlib, json, statistics, subprocess, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,exact,save_rows
from autoresearch.temp8.dotty_1.ultra_benchmark.polygon_flux import lib,stage,audit,TAU
N=67
GRID=9.
REF=8.70710678119
GATE=GRID-.9*(GRID-REF)
NTRIAL=16
BOXES=(8.978,8.887,8.802,GATE)
CAPS=(650,800,1050,1300)
HERE=Path(__file__).parent
# Each 9x9 source has fresh independent geometry; no archived or n66 fits.
ROOMS=(
 ((0,0,5,5,4,4,.204),(6,6,3,3,0,0,0.)),
 ((0,0,4,3,3,2,.235),(0,6,3,3,0,0,0.),(6,3,3,3,0,0,0.)),
 ((0,0,6,5,5,4,.145),(6,6,3,3,0,0,0.)),
 ((5,0,4,3,3,2,-.234),(0,2,3,3,0,0,0.),(3,6,3,3,0,0,0.)),
)
def make(t):
    rng=np.random.default_rng(855297+613*t)
    if t<4:
        nodes=np.array([(i,j)for i in range(9)for j in range(9)],float)
        perm=rng.permutation(9)
        gone=[9*i+int(perm[i])for i in range(9)]
        more=rng.choice(np.setdiff1d(np.arange(81),gone),81-N-len(gone),replace=False)
        z=np.delete(nodes,np.r_[gone,more],axis=0)+.5+rng.normal(0,.039,(N,2))
        alpha=rng.normal(0,.07,N)
        alpha+=(rng.random(N)<.16)*rng.choice([-1,1],N)*.23
        p=np.c_[z,alpha];box=9.;kind='vacancies'
    elif t<8:
        q=np.array([[.5,.5],[.5,8.5],[8.5,.5],[8.5,8.5]])
        while len(q)<N:
            sites=rng.uniform(.53,8.47,(256,2))
            dist=np.linalg.norm(sites[:,None,:]-q[None,:,:],axis=-1).min(axis=1)
            spot=int(np.argmax(dist))
            q=np.r_[q,sites[spot:spot+1,:]]
        a=rng.uniform(-.56,.56,N);a[rng.random(N)<.58]=0.
        p=np.c_[q,a];box=9.;kind='farthest'
    else:
        config=ROOMS[(t-8)%4]
        blocked=set();rot=[]
        for j,(x,y,w,h,k,l,a) in enumerate(config):
            bound={(i,j)for i in range(x,x+w)for j in range(y,y+h)}
            assert not(bound&blocked);blocked|=bound
            pause=rng.uniform(-.065,.065,2)
            org=np.array([x+w*.5,y+h*.5])+pause
            if k:
                a+=rng.uniform(-.027,.027)
                c,s=np.cos(a),np.sin(a)
                R=np.array([[c,-s],[s,c]])
                base=np.array([(u-(k-1)/2,v-(l-1)/2)for u in range(k)for v in range(l)])@R.T
                rot.extend([(*q,a)for q in base+org])
            else:
                d=(.5+np.sqrt(.125))*(1+4e-7)
                rot.extend([(*((i*d,j*d)+org),0.)for i in (-1,1)for j in (-1,1)])
                rot.append((*org,np.pi/4))
        ax=[(i+.5,j+.5,0.)for i in range(9)for j in range(9)if(i,j)not in blocked]
        k=len(ax)+len(rot)-N
        if k:
            gone=set(map(int,rng.choice(len(ax),k,replace=False)))
            ax=[q for i,q in enumerate(ax)if i not in gone]
        p=np.array([*ax,*rot],float);p[:,:2]*=1+3e-7;box=9*(1+3e-7)
        kind='mixed_rooms'
    assert len(p)==N
    for _ in range(t%4):
        p[:,:2]=np.c_[box-p[:,1],p[:,0]];p[:,2]+=np.pi/2
    if t%2:p[:,0]=box-p[:,0];p[:,2]=np.pi-p[:,2]
    p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return p,box,kind
def trial(xx):
    t,arm,cp=xx
    p,b,fam=make(t);d=lib(cp)
    trace=[]
    cpu=time.process_time();wall=time.perf_counter()
    for box,cap in zip(BOXES,CAPS,strict=True):
        p[:,:2]+=.5*(box-b);b=box
        q,st=stage(p,box,arm,cap,d)
        p=q;trace.append(st)
    opt_wall=time.perf_counter()-wall;opt_cpu=time.process_time()-cpu
    cpu=time.process_time();wall=time.perf_counter()
    cert,ps,q=exact(p)
    record=dict(t=t,arm=arm,source_family=fam,cert=cert,parsers=ps,trace=trace,
                mixed=int(np.count_nonzero(abs((q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)>.03)),
                accepted=bool(cert is not None and cert<GATE))
    timing=dict(t=t,arm=arm,opt_wall=opt_wall,opt_cpu=opt_cpu,cert_wall=time.perf_counter()-wall,cert_cpu=time.process_time()-cpu,
                evaluations=sum(s['calls']for s in trace))
    return record,q,timing
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(scope='one bounded production transfer, no n67 reference poses',n=N,grid=GRID,sealed_scalar=REF,gate=GATE,ntrial=NTRIAL,
              sides=BOXES,caps=CAPS,tau=TAU,arms=['polygon-area','squared SAT'],offer_strict_lt=REF,
              source_types=['vacancy grids','farthest space fills','independent analytic mixed rooms'])
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    so=o/'polygon_flux.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'polygon_flux.cpp'),'-o',str(so)],check=True)
    R=dict(configuration=spec,gradient_audit=audit(lib(so)),runs=[],best={})
    T=[]
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,p,timing in pool.map(trial,[(k,m,so)for k in range(NTRIAL)for m in ('area','sat')]):
            k=record['arm'];L=record['cert'];R['runs'].append(record);T.append(timing)
            print(record['t'],k,L,round(timing['opt_cpu'],3),timing['evaluations'],flush=True)
            if L is not None and L<R['best'].get(k,99.):
                R['best'][k]=L
                save_rows(o/f'{k}_best.csv',p)
            if L is not None and L<REF-1e-8:
                save_rows(o/f"offer_{k}_{record['t']}.csv",p)
            (o/'receipt.json').write_text(json.dumps(R,indent=2)+'\n')
            (o/'timings.json').write_text(json.dumps(T,indent=2)+'\n')
if __name__=='__main__':main()
