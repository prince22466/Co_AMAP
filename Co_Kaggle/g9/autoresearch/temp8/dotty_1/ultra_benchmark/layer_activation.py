"""Calibration only: activate collision stiffness by immutable tile labels."""
import argparse, csv, ctypes as ct, hashlib, json, statistics, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scipy.optimize import minimize
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,exact,save_rows
from autoresearch.temp8.dotty_1.ultra_benchmark.polygon_flux import lib,area,witness,audit,TAU,BUFFER
HERE=Path(__file__).parent
TARGET={5:2.7090,10:3.70825}
S13_10=3.7071067811865476
OFF=(.220,.103,.049,.022,0.)
LAM=(0.,.06,.24,.63,1.)
CAP=(180,250,300,390,500)
COUNT={5:16,10:48}
ARMS=('label_gate','uniform','full')
IBUFFER=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
_CACHE={}
def DLL(p):
    d=lib(p)
    if p not in _CACHE:
        d.labelled_total.argtypes=[BUFFER,IBUFFER,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_double,BUFFER,BUFFER]
        d.labelled_total.restype=ct.c_double;_CACHE[p]=True
    return d
def loss(d,x,Z,L,alpha,beta):
    x=np.ascontiguousarray(x,dtype=float);g=np.zeros_like(x);r=np.zeros(2)
    f=d.labelled_total(x,Z,len(Z),L,TAU,alpha,beta,g,r)
    return f,g,r
def check(d):
    rng=np.random.default_rng(8159833)
    x=np.c_[rng.uniform(.1,2.1,(10,2)),rng.uniform(-1,1,10)].ravel()
    Z=np.array([0]*5+[1]*5,np.int32)
    a,g,b=loss(d,x,Z,2.7,.67,.241)
    h=1e-7;v=rng.normal(size=len(x));v/=np.linalg.norm(v)
    e=abs((loss(d,x+h*v,Z,2.7,.67,.241)[0]-loss(d,x-h*v,Z,2.7,.67,.241)[0])/(2*h)-g@v)
    f1,g1,b1=loss(d,x,Z,2.7,1.,1.)
    f2,g2,b2=area(d,x,2.7)
    assert e<2e-8 and np.max(abs(g1-g2))<1e-13 and abs(f1-f2)<1e-13 and abs(b1.sum()-b2)<1e-13
    return dict(weighted_finite_difference_error=e,shared_full_loss_error=abs(f1-f2),
                shared_full_gradient_error=float(np.max(abs(g1-g2))),shared_overlap_partition_error=abs(b1.sum()-b2))
def plant(t):
    L=TARGET[5]+OFF[0]
    rng=np.random.default_rng(9183290+481*t)
    p=np.array([[.51,.51,0.],[.51,2.23,0.],[2.23,.51,0.],[2.23,2.23,0.],[1.00,1.08,np.pi/4]],float)
    p[:,:2]+=rng.normal(0,.026,p[:,:2].shape)
    p[4,2]+=rng.uniform(-.12,.12)
    z=np.array([0,0,0,1,1],np.int32)
    if t%2:p[:,0]=L-p[:,0];p[:,2]=np.pi-p[:,2]
    for _ in range((t//2)%4):
        p[:,:2]=np.c_[L-p[:,1],p[:,0]];p[:,2]+=np.pi/2
    p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return p,z
def cold(t,L):
    rng=np.random.default_rng(4629188+1987*t)
    arm0=[];grp0=np.array([.5*L,.5*L])
    f=rng.uniform(0,2*np.pi)
    v=np.array([np.cos(f),np.sin(f)])
    centers=[grp0+(rng.uniform(-.44,.44)-.16)*v,grp0+(rng.uniform(-.44,.44)+.16)*v]
    for label in (0,1):
        p=np.zeros((0,3))
        for k in range(5):
            nprop=512
            a=rng.choice([0.,-np.pi/4.,np.pi/4.,np.pi/12.,-np.pi/12.],nprop,p=[.43,.17,.17,.115,.115])
            a+=rng.normal(0,.052,nprop)
            h=.5*(abs(np.cos(a))+abs(np.sin(a)))+1e-4
            q=h[:,None]+(L-2*h[:,None])*rng.random((nprop,2))
            if len(p):
                g=pair_gaps(q,a,p[:,:2],p[:,2])
                good=g.min(1)>1e-5
                q=q[good];a=a[good]
            assert len(q)>0,(t,label,k)
            width=.07 if t%3==0 else .19 if t%3==1 else .27
            cost=np.linalg.norm(q-centers[label],axis=1)+rng.uniform(0,width,len(q))
            j=int(np.argmin(cost))
            p=np.r_[p,[[*q[j],a[j]]]]
        arm0.append(p)
    return np.concatenate(arm0),np.repeat([0,1],[5,5]).astype(np.int32)
def generate(n,t,d):
    L=TARGET[n]+OFF[0]
    p,z=plant(t) if n==5 else cold(t,L)
    ps=[multiroute(p[z==v])for v in (0,1)]
    assert all(v['side']for x in ps for v in x.values()),ps
    _,_,A=loss(d,p.ravel(),z,L,1.,1.)
    assert A[0]<1e-10 and A[1]>.005,(t,A)
    return p,z,ps,A
def stiffness(z,mode,w):
    N=len(z)
    total=N*(N-1)//2
    c=np.count_nonzero(z==0)*np.count_nonzero(z==1)
    k=total-c
    matched=k+w*c
    if mode=='label_gate':a,b=1.,w
    elif mode=='uniform':a=b=matched/total
    else:a=b=1.
    s=k*a+c*b
    if mode!='full':assert abs(s-matched)<1e-12
    return a,b,s
class Limit(Exception):pass
def stage(d,p,z,L,alpha,beta,cap):
    best=1e9,None;calls=0
    def fun(p):
        nonlocal calls,best
        if calls>=cap:raise Limit()
        calls+=1
        e,g,v=loss(d,p,z,L,alpha,beta)
        if e<best[0]:best=e,p.copy()
        return e,g
    try:
        r=minimize(fun,p.ravel(),method='L-BFGS-B',jac=True,
                   options=dict(maxiter=cap,maxfun=cap,ftol=1e-17,gtol=5e-10,maxls=38))
        q=r.x.reshape(-1,3)
    except Limit:q=best[1].reshape(-1,3)
    _,_,o=loss(d,q.ravel(),z,L,1.,1.)
    return q,dict(calls=calls,box=L,within_overlap=float(o[0]),cross_overlap=float(o[1]),
                  within_penalty=alpha,cross_penalty=beta)
def trial(xx):
    n,t,arm,cp=xx;d=DLL(cp)
    p,z,ps,A=generate(n,t,d)
    o0=OFF[0];L0=TARGET[n]+o0
    trace=[]
    for o,w,cap in zip(OFF,LAM,CAP,strict=True):
        L=TARGET[n]+o
        p[:,:2]+=.5*(L-L0);L0=L
        a,b,W=stiffness(z,arm,w)
        q,r=stage(d,p,z,L,a,b,cap);p=q;r['total_pair_stiffness']=float(W);trace.append(r)
    L,V,Q=exact(p)
    F=(Q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return dict(n=n,t=t,arm=arm,source_layers=ps,initial_area_partition=A.tolist(),trace=trace,certificate=L,
                parserv20=V,mixed=int(np.count_nonzero(abs(F)>.03)),
                accepted=bool(L is not None and L<TARGET[n]),
                beats_reference_n10=bool(n==10 and L is not None and L<S13_10-1e-8)),Q
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(scope='calibration only, frozen cold n10',target=TARGET,S13_n10_scalar=S13_10,
              draws=COUNT,offsets=OFF,ramps=LAM,caps=CAP,
              control=['uniform identical total pair stiffness at every stage','always full'],
              note='all IDs permanent and unit at every step; only label interactions weighted')
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    so=o/'layer_activation.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'layer_activation.cpp'),'-o',str(so)],check=True)
    d=dict(spec=spec,polygon_audit=audit(DLL(so)),labelled_audit=check(DLL(so)),fixtures={},runs=[],best={})
    f=o/'receipt.json'
    for n,L in TARGET.items():
        p=witness(n);v=multiroute(p)
        assert all(w['side'] and float(w['side'])<L for w in v.values())
        d['fixtures'][n]=v
        save_rows(o/f'positive_{n}.csv',p)
        u,z,ps,A=generate(n,0,DLL(so))
        for k in (0,1):save_rows(o/f'initial_{n}_layer{k}.csv',u[z==k])
        d['fixtures'][f'start_{n}']=dict(original_layers=ps,initial_overlap=A.tolist())
    f.write_text(json.dumps(d,indent=2)+'\n')
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,cand in pool.map(trial,[(n,t,arm,so)for n in TARGET for t in range(COUNT[n]) for arm in ARMS]):
            d['runs'].append(record);k=f"{record['n']}_{record['arm']}";L=record['certificate']
            if L is not None and L<d['best'].get(k,99.):
                d['best'][k]=L
                save_rows(o/f'{k}_best.csv',cand)
            if len(d['runs'])%12==0:
                print(len(d['runs']),d['best'],flush=True)
                f.write_text(json.dumps(d,indent=2)+'\n')
    f.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
