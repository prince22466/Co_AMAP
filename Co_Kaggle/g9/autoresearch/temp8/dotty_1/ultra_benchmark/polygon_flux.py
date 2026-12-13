"""Matched blind n5/n10 calibration of polygon-area vs SAT loss."""
import argparse, csv, ctypes as ct, hashlib, json, statistics, subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.temp8.dotty_1.vacancy_relax import residual
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,exact,save_rows
HERE=Path(__file__).parent
TARGET={5:2.710,10:3.710}
STEPS=[.210,.078,.024,0.]
CAPS=(300,410,460,600)
STARTS=48
TAU=.001
BUFFER=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
_CACHE={}
def lib(path):
    if path not in _CACHE:
        d=ct.CDLL(str(path))
        d.overlap_sq_flux.argtypes=[BUFFER,BUFFER];d.overlap_sq_flux.restype=ct.c_double
        d.square_total.argtypes=[BUFFER,ct.c_int,ct.c_double,ct.c_double,BUFFER,BUFFER];d.square_total.restype=ct.c_double
        _CACHE[path]=d
    return _CACHE[path]
def area(d,x,L):
    x=np.ascontiguousarray(x,dtype=float);g=np.zeros_like(x);r=np.zeros(1)
    f=d.square_total(x,len(x)//3,L,TAU,g,r)
    return f,g,r.item()
def vertices(q):
    x,y,a=q;u=np.array([np.cos(a),np.sin(a)])
    v=np.array([-u[1],u[0]])
    return np.array([-.5*u-.5*v,.5*u-.5*v,.5*u+.5*v,-.5*u+.5*v])+[x,y]
def rot(q):
    a=q[2];c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])
def alternate_area(x):
    p=x.reshape((-1,3));U,V=map(vertices,p)
    pts=[*U[np.max(np.abs((U-p[1,:2])@rot(p[1])),axis=1)<.5000000000001],
         *V[np.max(np.abs((V-p[0,:2])@rot(p[0])),axis=1)<.5000000000001]]
    for i in range(4):
        for j in range(4):
            t=U[(i+1)%4]-U[i];u=V[(j+1)%4]-V[j]
            A=np.column_stack((t,-u))
            if abs(np.linalg.det(A))<1e-14:continue
            k,b=np.linalg.solve(A,V[j]-U[i])
            if 0<=k<=1 and 0<=b<=1:pts.append(U[i]+k*t)
    if len(pts)<3:return 0.
    z=np.array(pts);z-=z.mean(0)
    z=z[np.argsort(np.arctan2(z[:,1],z[:,0]))]
    return float(.5*abs(z[:,0]@np.roll(z[:,1],-1)-z[:,1]@np.roll(z[:,0],-1)))
def audit(d):
    rng=np.random.default_rng(216459)
    worst_area=0.;worst_der=0.;worst_translation=0.
    for i in range(128):
        p=np.r_[rng.uniform(-1,1,2),rng.uniform(-.72,.72),rng.uniform(-1,1,2),rng.uniform(-.72,.72)]
        g=np.zeros(6);z=d.overlap_sq_flux(p,g)
        expected=alternate_area(p)
        worst_area=max(worst_area,abs(z-expected))
        direction=rng.normal(size=6)
        direction/=np.linalg.norm(direction)
        h=1.0e-7
        r=d.overlap_sq_flux(p+h*direction,np.zeros(6))
        s=d.overlap_sq_flux(p-h*direction,np.zeros(6))
        worst_der=max(worst_der,abs((r-s)/2/h-g@direction))
        worst_translation=max(worst_translation,np.max(abs(g[:2]+g[3:5])))
    assert worst_area<1e-11 and worst_der<2e-8 and worst_translation<1e-10
    p=np.array([.5,.5,0.,1.2,.6,0.])
    G=np.zeros(6)
    assert abs(d.overlap_sq_flux(p,G)-.27)<1e-12
    return dict(pairs=128,independent_vertex_area_error=worst_area,flux_finite_difference_error=worst_der,
                joint_translation_null=worst_translation)
def witness(n):
    w=2.+np.sqrt(.5);u=1+3e-7
    f=np.array([[.5,.5,0.],[.5,w-.5,0.],[w-.5,.5,0.],[w-.5,w-.5,0.],[w*.5,w*.5,np.pi/4]])
    if n==10:
        g=np.array([[.5,w+.5,0.],[1.5,w+.5,0.],[w+.5,.5,0.],[w+.5,1.5,0.],[w+.5,w+.5,0.]])
        f=np.r_[f,g]
    f[:,:2]*=u
    return f
def seed(n,t):
    rng=np.random.default_rng(17288+70133*t+n*717)
    L=TARGET[n]+STEPS[0]
    if t%3==0:
        k=int(np.ceil(np.sqrt(n)))+1
        g=np.array([(i,j)for i in range(k)for j in range(k)],float)
        p0=g[rng.choice(len(g),n,False)]/(k-1)
        p0=.14+.72*p0
    elif t%3==1:
        p0=np.array([[.50,.50]]) if t%2 else np.array([[.24,.31]])
        while len(p0)<n:
            x=rng.uniform(.110,.890,(96,2))
            d=np.linalg.norm(x[:,None,:]-p0[None,:,:],axis=2).min(1)
            p0=np.r_[p0,x[np.argmax(d):np.argmax(d)+1]]
    else:
        phase=rng.uniform(0,2*np.pi)
        a=np.arange(n)*2.399963229728653+phase
        r=.408*np.sqrt((np.arange(n)+.6)/n)
        p0=.5+np.c_[r*np.cos(a),r*np.sin(a)]
    p0+=rng.normal(0,.026,p0.shape)
    av=rng.uniform(-.72,.72,n)
    av[rng.random(n)<.38]=0.
    return np.c_[p0*L,av]
class EvaluationLimit(Exception):pass
def stage(q,L,arm,budget,d):
    best=1e9,None
    calls=0
    def fun(z):
        nonlocal best,calls
        if calls>=budget:raise EvaluationLimit()
        calls+=1
        if arm=='area':
            v,g,_=area(d,z,L)
        else:
            v,g,e=residual(z,L)
        if v<best[0]:best=v,z.copy()
        return v,g
    try:
        res=minimize(fun,q.ravel(),method='L-BFGS-B',jac=True,
                     options=dict(maxiter=budget,maxfun=budget,ftol=1e-17,gtol=5e-10,maxls=38))
        q0=res.x.reshape(-1,3)
        f=res.fun;status=str(res.message)
    except EvaluationLimit:
        q0=best[1].reshape(-1,3)
        f=best[0];status='matched evaluation budget'
    f2,_,overlap=area(d,q0.ravel(),L)
    sat,_,peak=residual(q0.ravel(),L)
    return q0,dict(box=L,objective=f,calls=calls,status=status,sat=sat,peak=peak,exact_area=overlap)
def trial(spec):
    n,t,arm,cp=spec
    p=seed(n,t);d=lib(cp)
    trace=[];L0=TARGET[n]+STEPS[0]
    for w,cap in zip(STEPS,CAPS,strict=True):
        L=TARGET[n]+w
        p[:,:2]+=.5*(L-L0);L0=L
        p,st=stage(p,L,arm,cap,d);trace.append(st)
    cert,ps,q=exact(p)
    record=dict(n=n,t=t,arm=arm,start_type=t%3,cert=cert,parsers=ps,trace=trace,
                mixed=int(np.count_nonzero(abs((q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)>.03)),
                accepted=bool(cert is not None and cert<TARGET[n]))
    return record,q
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(scope='strict calibration only',target=TARGET,ntrial=STARTS,offsets=STEPS,caps=CAPS,tau=TAU,
              inputs='three fresh coordinate-blind generators; planted geometry checked separately and never used as input',
              production='none without root approval')
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    so=o/'polygon_flux.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'polygon_flux.cpp'),'-o',str(so)],check=True)
    d=dict(configuration=spec,gradient_audit=audit(lib(so)),fixtures={},runs=[],best={})
    for n,L in TARGET.items():
        p=witness(n);v=multiroute(p)
        assert all(w['side'] and float(w['side'])<L for w in v.values())
        d['fixtures'][n]=v
        save_rows(o/f'positive_{n}.csv',p)
    def write():
        (o/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
    write()
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,p in pool.map(trial,[(n,t,arm,so)for n in TARGET for t in range(STARTS)for arm in ('area','sat')]):
            k=f"{record['n']}_{record['arm']}";L=record['cert'];d['runs'].append(record)
            if L is not None and L<d['best'].get(k,99.):
                d['best'][k]=L
                save_rows(o/f'{k}_best.csv',p)
            if len(d['runs'])%8==0:
                write();print(len(d['runs']),d['best'],flush=True)
    write()
if __name__=='__main__':main()
