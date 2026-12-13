"""Independent interval-order and explicit polygon chord audit of true restarts."""
import argparse, csv, hashlib,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap
CORNERS=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
PICKS=(('run','seed0_1_reversed_release_topology_91.csv'),
       ('run','seed0_0_reversed_release_topology_91.csv'),
       ('contract_run','seed0_0_unconstrained_width_91.csv'),
       ('contract_run','seed0_3_core_guard_width_91.csv'),
       ('contract_run','seed1_5_unconstrained_width_91.csv'))
def reserve(p,a):
    theta=abs(wrap(p[:,2]))
    h=.5*(np.cos(theta)-np.sin(theta))
    low=p[:,a]-h;upper=p[:,a]+h
    candidate=[]
    for x in sorted(low):
        J=np.flatnonzero(low<=x+1e-14)
        if len(J)<10:continue
        K=J[np.argsort(-upper[J],kind='stable')[:10]]
        sep=float(max(low[K])-min(upper[K]))
        candidate.append((sep,tuple(map(int,K))))
    z,k=min(candidate)
    return dict(axis=a,minimum_ten_core_separation_gap=z,labels=k,
         endpoint_motion_radius_if_positive=max(0.,z/2.))
def peak(p,a):
    theta=p[:,2]
    u=np.c_[np.cos(theta),np.sin(theta)]
    v=np.c_[-u[:,1],u[:,0]]
    P=p[:,None,:2]+CORNERS[None,:,0,None]*u[:,None,:]+CORNERS[None,:,1,None]*v[:,None,:]
    V=np.roll(P,-1,axis=1)
    knot=np.unique(P[:,:,a])
    t=np.r_[knot-2e-10,knot+2e-10]
    v0=P[None,:,:,a];v1=V[None,:,:,a]
    T=t[:,None,None]
    masks=((v0<=T)&(T<v1))|((v1<=T)&(T<v0))
    u0=P[None,:,:,1-a];u1=V[None,:,:,1-a]
    with np.errstate(divide='ignore',invalid='ignore'):
        z=u0+(T-v0)/(v1-v0)*(u1-u0)
    lo=np.where(masks,z,np.inf).min(2);hi=np.where(masks,z,-np.inf).max(2)
    ch=np.where(masks.sum(2)>=2,hi-lo,0.)
    mass=ch.sum(1);j=int(np.argmax(mass))
    return dict(axis=a,explicit_polygon_load=float(mass[j]),ordinate=float(t[j]),vertex_breakpoints=len(knot))
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('archive',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    records=[]
    for R,file in PICKS:
        p=z.archive/R/file
        [(n,raw)]=list(groups(p));P=np.array(raw,float);assert n==91
        t=routes(n,raw);assert all(x['side']for x in t.values())
        r=[reserve(P,a)for a in (0,1)]
        m=[peak(P,a)for a in (0,1)]
        records.append(dict(path=f'{R}/{file}',side=max(float(x['side'])for x in t.values()),
                     arch_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),routes=t,reserve=r,polygon_projection=m))
    (D/'receipt.json').write_text(json.dumps(dict(records=records),indent=2)+'\n')
    print([(a['path'],a['side'],[t['minimum_ten_core_separation_gap']for t in a['reserve']],[t['explicit_polygon_load']for t in a['polygon_projection']])for a in records])
if __name__=='__main__':main()
