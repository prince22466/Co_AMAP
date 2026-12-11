"""Calibration only: fractional periodic optimization, cyclic cuts and open release."""
import argparse, csv, ctypes as ct, hashlib, json, statistics, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scipy.optimize import minimize
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,exact,save_rows
from autoresearch.temp8.dotty_1.ultra_benchmark.polygon_flux import lib,area,seed,witness,audit,TAU,BUFFER
HERE=Path(__file__).parent
N=10
GOAL=3.70825
PLANT=2.7099
NTRIAL=32
NPLANT=16
BEFORE=(4.075,3.988)
AFTER=(3.916,3.808,GOAL)
PRE_CAP=(230,320)
POST_CAP=(330,430,590)
CUTS=2
_CACHE={}
def DLL(p):
    d=lib(p)
    if p not in _CACHE:
        d.torus_total.argtypes=[BUFFER,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_double,BUFFER,BUFFER]
        d.torus_total.restype=ct.c_double
        _CACHE[p]=True
    return d
def basis(L,rr,ss):
    return np.array([[L*np.exp(rr),L*ss],[0.,L*np.exp(-rr)]])
def world(p,B,L):
    q=p.copy()
    q[:,:2]=(q[:,:2]-.5)@B.T+.5*L
    return q
def period(d,z,B):
    x=np.ascontiguousarray(z,dtype=float);g=np.zeros_like(x);r=np.zeros(1)
    f=d.torus_total(x,len(x)//3,float(B[0,0]),float(B[1,1]),float(B[0,1]),TAU,g,r)
    return f,g,r.item()
def objective(d,z,B,L,w):
    p=z.reshape(-1,3)
    v=0.;g=np.zeros_like(p)
    if w<1.:
        f,dg,_=area(d,world(p,B,L).ravel(),L)
        dg=dg.reshape(-1,3)
        dg[:,:2]=dg[:,:2]@B
        v+=(1.-w)*f
        g+=(1.-w)*dg
    if w>0.:
        f,dg,_=period(d,z,B)
        v+=w*f
        g+=w*dg.reshape(-1,3)
    return v,g.ravel()
class Limit(Exception):pass
def stage(d,p,B,L,w,cap):
    calls=0;best=1e9,None
    def fun(z):
        nonlocal calls,best
        if calls>=cap:raise Limit()
        calls+=1
        e,g=objective(d,z,B,L,w)
        if e<best[0]:best=e,z.copy()
        return e,g
    try:
        # Frac bounds cover adjacent charts. Periodic prefit does not require
        # reducing each iterate mod one while the optimizer takes steps.
        res=minimize(fun,p.ravel(),jac=True,method='L-BFGS-B',bounds=[(-.65,1.65),(-.65,1.65),(None,None)]*len(p),
                     options=dict(maxiter=cap,maxfun=cap,ftol=1e-17,gtol=5e-10,maxls=38))
        q=res.x.reshape(-1,3);value=res.fun
    except Limit:q=best[1].reshape(-1,3);value=best[0]
    _,_,a=area(d,world(q,B,L).ravel(),L)
    _,_,b=period(d,q.ravel(),B)
    return q,dict(side=L,w=w,calls=calls,value=value,open_area=a,periodic_area=b,basis=B.tolist())
def chart(p,o):
    q=p.copy();q[:,:2]=(q[:,:2]-np.array(o))%1.
    return q
def gaps(a,r):
    points=np.unique(np.r_[0.,a%1.,(a-r)%1.,(a+r)%1.])
    nxt=np.r_[points[1:],points[0]+1.]
    return np.unique(np.r_[points,((points+nxt)/2)%1])
def cuts(d,p,B,L,K):
    rad=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
    cx=gaps(p[:,0],rad/B[0,0]);cy=gaps(p[:,1],rad/B[1,1])
    O=np.array([(f,g)for f in cx for g in cy])
    U=(p[None,:,:2]-O[:,None,:])%1.
    D=(U-.5)@B.T+.5*L
    wall=np.minimum(D,L-D)
    over=np.square(np.maximum(0.,rad[None,:,None]+2e-8-wall)).sum(axis=(1,2))
    candidates=np.argsort(over,kind='stable')[:min(64,len(over))]
    entries=[]
    for j in candidates:
        c=O[j];q=chart(p,c)
        e,gg,raw=area(d,world(q,B,L).ravel(),L)
        entries.append((e,tuple(c),q,raw,float(over[j])))
    entries.sort(key=lambda t:(t[0],t[1]))
    keep=[]
    for v in entries:
        x=np.array(v[1])
        if not keep or all(np.linalg.norm((x-np.array(z[1])+.5)%1.-.5)>.085 for z in keep):
            keep.append(v)
        if len(keep)==K:break
    for v in entries:
        if len(keep)>=K:break
        if v[1]not in [x[1]for x in keep]:keep.append(v)
    return keep
def sanity(d):
    rng=np.random.default_rng(413532)
    q=np.c_[rng.uniform(0,1,(7,2)),rng.uniform(-.72,.72,7)]
    B=basis(3.88,.085,-.133)
    z=q.ravel();y=rng.normal(size=len(z));y/=np.linalg.norm(y)
    e,g,a=period(d,z,B)
    H=1e-7
    f=(period(d,z+H*y,B)[0]-period(d,z-H*y,B)[0])/(2*H)
    q[:,:2]+=rng.integers(-2,3,(7,2))
    e2,g2,a2=period(d,q.ravel(),B)
    assert abs(e-e2)<1e-12 and max(abs(g-g2))<1e-11
    assert abs(f-y@g)<1.e-7
    return {'integer_particle_wrap_energy_error':abs(e-e2),'gradient_directional_error':abs(f-y@g)}
def plant(o,d):
    p=witness(5);p,_=center(p);p[:,:2]+=.5*PLANT
    B=np.eye(2)*PLANT;rng=np.random.default_rng(997183)
    base=p.copy();base[:,:2]/=PLANT
    test=[]
    example=None
    for t in range(NPLANT):
        shift=rng.random(2)
        q=base.copy();q[:,:2]=(q[:,:2]+shift)%1.
        raw=multiroute(world(q,B,PLANT))
        _,c,qq,ar,wall=cuts(d,q,B,PLANT,1)[0]
        fit=world(qq,B,PLANT);v=multiroute(fit)
        before=max(float(x['side'])for x in raw.values()) if all(x['side']for x in raw.values())else None
        after=max(float(x['side'])for x in v.values()) if all(x['side']for x in v.values())else None
        test.append(dict(t=t,shift=shift.tolist(),cut=c,raw_side=before,opened_side=after,parsers=v,wall=wall))
        assert after is not None and after<PLANT
        if (before is None or before>=PLANT) and example is None:
            save_rows(o/'plant_wrapped.csv',world(q,B,PLANT));save_rows(o/'plant_uncut.csv',fit)
            example=t
    assert example is not None
    return test
def trial(xx):
    t,arm,cp=xx;d=DLL(cp)
    rng=np.random.default_rng(311845+9177*t)
    rr=rng.uniform(-.067,.067);ss=rng.uniform(-.158,.158)
    z=seed(N,t+1000);z[:,:2]/=3.920
    flow=[];q=z.copy()
    for box,cap,r in zip(BEFORE,PRE_CAP,(1.,.78),strict=True):
        B=basis(box,rr*r,ss*r)
        w=1. if arm=='periodic' else 0.
        q,st=stage(d,q,B,box,w,cap)
        flow.append(st)
    cutbasis=basis(AFTER[0],rr*.60,ss*.60)
    bestcuts=cuts(d,q,cutbasis,AFTER[0],CUTS)
    if arm=='direct':
        retained=q.copy()
        e,_,a=area(d,world(retained,cutbasis,AFTER[0]).ravel(),AFTER[0])
        bestcuts=[(e,None,retained,a,None),*bestcuts[:CUTS-1]]
    out=dict(t=t,arm=arm,source_shape=[rr,ss],pre=flow,choices=[])
    best=(99.,None)
    for cost,o,p,raw,wall in bestcuts:
        trace=[]
        for k,(b,k2,r)in enumerate(zip(AFTER,POST_CAP,(.60,.31,0.),strict=True)):
            w=[.54,.21,0.][k] if arm=='periodic' else 0.
            p,st=stage(d,p,basis(b,rr*r,ss*r),b,w,k2)
            trace.append(st)
        p0=world(p,np.eye(2)*GOAL,GOAL)
        L,V,Q=exact(p0)
        out['choices'].append(dict(cut=o,watched_open_area=raw,wall_proxy=wall,objective_after_cut=cost,trace=trace,
                                   certificate=L,exact=V))
        if L is not None and L<best[0]:best=(L,Q.copy())
    out['best']=best[0]
    return out,best
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(scope='calibration only',n=N,blind_goal=GOAL,starts=NTRIAL,origin_choices=CUTS,
              pre=BEFORE,post=AFTER,pre_caps=PRE_CAP,post_caps=POST_CAP,plant_trials=NPLANT,
              control='direct open, one uncut and one best cyclic chart; same fractional centers and cell/eval schedules',
              no_external_or_production_geometry=True)
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    so=o/'periodic_open.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'periodic_open.cpp'),'-o',str(so)],check=True)
    d=dict(spec=spec,polygon_audit=audit(DLL(so)),periodic_audit=sanity(DLL(so)),planted=plant(o,DLL(so)),runs=[],best={})
    f=o/'receipt.json'
    f.write_text(json.dumps(d,indent=2)+'\n')
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,cand in pool.map(trial,[(t,arm,so)for t in range(NTRIAL)for arm in ('periodic','direct')]):
            d['runs'].append(record);k=record['arm'];L,p=cand
            if L<d['best'].get(k,99.):
                d['best'][k]=L
                save_rows(o/f'{k}_best.csv',p)
            if len(d['runs'])%4==0:
                print(len(d['runs']),d['best'],flush=True)
                f.write_text(json.dumps(d,indent=2)+'\n')
    f.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
