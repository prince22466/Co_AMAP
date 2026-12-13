"""Same-area D4 octagon → square continuation: calibration only."""
import argparse, csv, ctypes as ct, hashlib, json, subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,exact,save_rows
from autoresearch.temp8.dotty_1.ultra_benchmark.polygon_flux import lib,area,seed,witness,audit,TAU,BUFFER
from autoresearch.temp8.dotty_1.ultra_benchmark.connected import change
HERE=Path(__file__).parent
TARGET={4:2.0012,10:3.70825}
COUNTS={4:16,10:48}
OFF=(.235,.162,.094,.052,.022,0.)
CUTS=(.95,.79,.60,.40,.20,0.)
CAP=(220,300,360,450,500,630)
U=np.array([(1,0),(-1,0),(0,1),(0,-1),
            *[(np.sqrt(.5)*i,np.sqrt(.5)*j) for i,j in product((-1,1),repeat=2)]])
IP=np.array(list(product((-.5,.5),repeat=2)))
_CACHE={}
def DLL(p):
    d=lib(p)
    if p not in _CACHE:
        d.oct_total.argtypes=[BUFFER,ct.c_int,ct.c_double,ct.c_double,ct.c_double,BUFFER,BUFFER]
        d.oct_total.restype=ct.c_double
        _CACHE[p]=True
    return d
def loss(d,x,L,t):
    x=np.ascontiguousarray(x,dtype=float);g=np.zeros_like(x);r=np.zeros(3)
    f=d.oct_total(x,len(x)//3,L,t,TAU,g,r)
    return f,g,r
def supports(L,t):
    h=L/np.sqrt(4.-2.*t*t);b=(2.-t)*h*np.sqrt(.5)
    return np.r_[np.full(4,h),np.full(4,b)]
def pose_vertices(p):
    a=p[:,2]
    u=np.c_[np.cos(a),np.sin(a)]
    v=np.c_[-u[:,1],u[:,0]]
    return p[:,None,:2]+IP[None,:,:1]*u[:,None,:]+IP[None,:,1:]*v[:,None,:]
def slacks(q,L,t):
    P=pose_vertices(q)-.5*L
    return supports(L,t)-np.einsum('nvc,kc->nvk',P,U).max(1)
def polygon_area(L,t):
    q=supports(L,t)[0];b=q*(1.-t)
    P=np.array(list(set([(i*q,j*b)for i,j in product((-1,1),repeat=2)]+[(i*b,j*q)for i,j in product((-1,1),repeat=2)])))
    P=P[np.argsort(np.arctan2(P[:,1],P[:,0]))]
    x,y=P.T
    return abs(.5*(x@np.roll(y,-1)-y@np.roll(x,-1)))
def audit_oct(d):
    bb=max(abs(polygon_area(3.772,d)-3.772**2)for d in CUTS)
    assert bb<1e-12
    rng=np.random.default_rng(413532)
    q=np.c_[rng.uniform(.28,2.52,(9,2)),rng.uniform(-.72,.72,9)]
    z=q.ravel();y=rng.normal(size=len(z));y/=np.linalg.norm(y)
    e,g,a=loss(d,z,2.84,.87)
    H=1e-7
    f=(loss(d,z+H*y,2.84,.87)[0]-loss(d,z-H*y,2.84,.87)[0])/(2*H)
    w=q.copy();w[:,:2]=np.c_[2.84-q[:,1],q[:,0]];w[:,2]+=np.pi/2
    k=loss(d,w.ravel(),2.84,.87)[0]
    assert abs(e-k)<1e-12 and abs(f-y@g)<1.e-7
    return dict(independent_polygon_area_loss=bb,objective_D4_rotation_error=abs(e-k),gradient_directional_error=abs(f-y@g))
def plant(t):
    L=TARGET[4]+OFF[0]
    rng=np.random.default_rng(836321+651*t)
    a=np.pi/4+rng.uniform(-.091,.091)
    u=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    X=np.array(list(product([-.5,.5],repeat=2)))*(1.+8e-6)
    y=X@u.T+.5*L+rng.uniform(-.017,.017,2)
    p=np.c_[y,np.repeat(a,4)]
    v=multiroute(p)
    assert all(x['side'] and float(x['side'])>L for x in v.values())
    sco=float(np.min(slacks(p,L,CUTS[0])));ssq=float(np.min(slacks(p,L,0.)))
    assert sco>2e-6 and ssq<-.1
    return p,dict(oct_min_wall_clearance=sco,square_min_wall_clearance=ssq,exact_source_open=v)
def cold(t):
    L=TARGET[10]+OFF[0]
    p=seed(10,3000+t)
    p[:,:2]+=.5*(L-3.920)
    return p,None
class Limit(Exception):pass
def stage(d,p,L,t,cap):
    calls=0;best=1e9,None
    def fun(z):
        nonlocal calls,best
        if calls>=cap:raise Limit()
        calls+=1
        e,g,v=loss(d,z,L,t)
        if e<best[0]:best=e,z.copy()
        return e,g
    try:
        r=minimize(fun,p.ravel(),method='L-BFGS-B',jac=True,
                   options=dict(maxiter=cap,maxfun=cap,ftol=1e-17,gtol=5e-10,maxls=38))
        q=r.x.reshape(-1,3)
    except Limit:q=best[1].reshape(-1,3)
    f,_,W=loss(d,q.ravel(),L,t)
    S=slacks(q,L,t)
    return q,dict(calls=calls,box_equivalent=L,cut=t,h=float(supports(L,t)[0]),
                  shear=False,wall_and_area_loss=f,pair_overlap_area=float(W[0]),axis_wall_penalty=float(W[1]),diag_wall_penalty=float(W[2]),
                  axial_near_contact=int(np.count_nonzero(abs(S[:,:4])<.006)),
                  diagonal_near_contact=int(np.count_nonzero(abs(S[:,4:])<.006)),
                  worst_axis_margin=float(S[:,:4].min()),worst_diag_margin=float(S[:,4:].min()))
def trial(xx):
    n,t,arm,cp=xx;d=DLL(cp)
    p,v=plant(t) if n==4 else cold(t)
    L0=TARGET[n]+OFF[0]
    trace=[]
    begin=p.copy()
    for o,r,cap in zip(OFF,CUTS,CAP,strict=True):
        L=TARGET[n]+o;p[:,:2]+=.5*(L-L0);L0=L
        p,s=stage(d,p,L,r if arm=='octagon' else 0.,cap)
        trace.append(s)
    L,V,Q=exact(p)
    return dict(n=n,t=t,arm=arm,start=v,trace=trace,certificate=L,v20=V,
                topology_from_start=change(begin,Q),
                tallest_folded_angle=float(np.max(abs((Q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4))),
                accepted=bool(L is not None and L<TARGET[n])),Q
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(scope='calibration only',target=TARGET,trials=COUNTS,offsets=OFF,cut_proportions=CUTS,caps=CAP,
               control='same 8 support-plane terms at equivalent-area square',
               note='no time-dependent asymmetry, no aspect change to individual unit squares, no production geometry')
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    so=o/'octagon_open.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'octagon_open.cpp'),'-o',str(so)],check=True)
    d=dict(spec=spec,polygon_audit=audit(DLL(so)),oct_audit=audit_oct(DLL(so)),runs=[],paired=[],best={})
    f=o/'receipt.json'
    p0,s=plant(0);save_rows(o/'plant_initial.csv',p0);d['plant_initial']=s
    W=witness(10);V=multiroute(W)
    assert all(v['side'] and float(v['side'])<TARGET[10]for v in V.values())
    d['blind_independent_control']=V;save_rows(o/'blind_threshold_fixture.csv',W)
    f.write_text(json.dumps(d,indent=2)+'\n')
    keep={}
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,cand in pool.map(trial,[(n,t,arm,so)for n in TARGET for t in range(COUNTS[n]) for arm in ('octagon','square')]):
            d['runs'].append(record);k=f"{record['n']}_{record['arm']}";L=record['certificate']
            if L is not None and L<d['best'].get(k,99.):
                d['best'][k]=L
                save_rows(o/f'{k}_best.csv',cand)
            id0=record['n'],record['t']
            if id0 not in keep:keep[id0]=cand
            else:
                d['paired'].append(dict(n=record['n'],t=record['t'],between_final=change(keep.pop(id0),cand)))
            if len(d['runs'])%8==0:
                print(len(d['runs']),d['best'],flush=True)
                f.write_text(json.dumps(d,indent=2)+'\n')
    f.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
