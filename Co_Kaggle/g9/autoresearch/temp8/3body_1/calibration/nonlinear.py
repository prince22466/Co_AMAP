"""Nonlinear vertex-clearance minimization for a chosen separating topology."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from closure import load,side
from pilot import center,half
from refit import checks

CORNERS=np.array(list(product((-.5,.5),repeat=2)))
GAP=3e-8

def axes(p):
    i,j=np.triu_indices(len(p),1)
    a=np.stack([p[i,2],p[i,2]+np.pi/2,p[j,2],p[j,2]+np.pi/2],axis=1)
    u=np.stack([np.cos(a),np.sin(a)],axis=2)
    d=np.einsum('ic,ikc->ik', p[j,:2]-p[i,:2],u)
    k=(np.abs(d)-half(p[i,2,None]-a)-half(p[j,2,None]-a)).argmax(axis=1)
    x,y=np.where(k<2,i,j),np.where(k<2,j,i)
    rot=(k%2)*np.pi/2 + np.where(d[np.arange(len(k)),k]*(1-2*(k>=2))<0,np.pi,0.)
    return x,y,rot

def rotate(x,y,a):
    c,s=np.cos(a),np.sin(a)
    return np.stack([x*c-y*s,x*s+y*c],axis=-1)

def inequalities(p,L,topology):
    a=p[:,2]
    v=p[:,None,:2]+rotate(CORNERS[:,0],CORNERS[:,1],a[:,None])
    i,j,rot=topology
    u=rotate(1,0,a[i]+rot)
    room=np.einsum('ijk,ik->ij',v[j]-p[i,None,:2],u)-(.5+GAP)
    return np.r_[room.ravel(),v.ravel()-GAP,(L-GAP-v).ravel()]

def optimize(p,free,tries):
    n=len(p)
    q=center(p,side(p)+.01)
    L=side(q)+.02
    for _ in range(tries):
        topo=axes(q)
        angles=q[:,2].copy()
        def unpack(x):
            return x[:-1].reshape(n,3) if free else np.c_[x[:-1].reshape(n,2),angles]
        def f(x):
            return inequalities(unpack(x),x[-1],topo)
        start=np.r_[(q if free else q[:,:2]).ravel(),L]
        obj=np.r_[np.zeros(len(start)-1),1.]
        result=minimize(lambda x:x[-1],start,jac=lambda x:obj,
                        constraints=[{'type':'ineq','fun':f}],method='SLSQP',
                        options={'maxiter':130,'ftol':3e-12})
        q,L=unpack(result.x),result.x[-1]
    return q,float(np.min(f(result.x))),int(result.status)

def work(job):
    n,start,p,free=job
    rng=np.random.default_rng(3741+start)
    q=p.copy()
    if start:
        magnitude=[0,.015,.045,.09][1+(start-1)%3]
        q[:,:2]+=rng.normal(0,magnitude,q[:,:2].shape)
        q[:,2]+=rng.normal(0,magnitude,q.shape[0])
    q,slack,status=optimize(q,free,2)
    # Exact-parser inputs do not depend on SLSQP's success flag.
    v=checks(q) if slack>=-1e-8 else {}
    cert=max(float(t['side']) for t in v.values()) if v and all(t['side'] is not None for t in v.values()) else None
    return dict(n=n,start=start,free=free,status=status,min_slack=slack,cert_side=cert),q

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('gate_receipt',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True)
    s5=load(a.archive)
    gates={r['n']:r for r in json.loads(a.gate_receipt.read_text())['gates']}
    grid=np.array([(i*1.04,j*1.04,0.) for i,j in product(range(2),repeat=2)])
    q,res,_=optimize(grid,True,2)
    v=checks(q)
    assert res>=-1e-8 and all(x['side'] is not None and float(x['side'])<2.000001 for x in v.values())
    bad=np.array([[.5,.5,0.],[.9,.55,.12]])
    assert np.min(inequalities(bad,3.,axes(bad)))<-.4
    assert all(x['side'] is None for x in checks(bad).values())
    jobs=[(n,start,s5[n],free) for n,count in ((11,16),(28,5))
          for start,free in product(range(count),(False,True))]
    rows=[]
    with ProcessPoolExecutor(5) as pool:
        for record,q in pool.map(work,jobs):
            rows.append(record)
            n=record['n']
            if record['cert_side'] is None or record['cert_side']>=gates[n]['s13']-1e-8:
                continue
            with (a.out/f"offer_{n}_{record['start']}_{record['free']}.csv").open('w',newline='') as stream:
                w=csv.writer(stream)
                w.writerow(('id','n','square_id','x','y','angle'))
                for j,p in enumerate(q):
                    w.writerow([n*(n-1)//2+j,n,j,*[format(u,'.16g') for u in p]])
    (a.out/'receipt.json').write_text(json.dumps(dict(control_v20=v,cases=rows),indent=2)+'\n')

if __name__=='__main__':
    main()
