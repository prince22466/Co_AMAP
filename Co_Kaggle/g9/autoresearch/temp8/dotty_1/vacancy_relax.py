"""Locally refit independent centers/angles of grids with six missing tiles."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from autoresearch.common.geometry import bounds, groups, save_candidates
from autoresearch.common.score_official import verify

MARGIN = 2e-8

def residual(z, L):
    p = z.reshape(-1, 3)
    xy, a = p[:, :2], p[:, 2]
    c, s = np.cos(a), np.sin(a)
    hw = (abs(c) + abs(s)) / 2
    dh = (-s * np.sign(c) + c * np.sign(s)) / 2
    low = np.maximum(0, hw[:,None] + MARGIN - xy)
    high = np.maximum(0, hw[:,None] + MARGIN + xy - L)
    energy = float(np.sum(low**2 + high**2))
    peak = float(max(np.max(low), np.max(high)))
    grad = np.column_stack((2 * (high - low), 2*(low+high).sum(axis=1)*dh))
    pairs = cKDTree(xy).query_pairs(2.01, output_type='ndarray')
    if not len(pairs):
        return energy, grad.ravel(), peak
    i,j = pairs.T
    d = xy[j]-xy[i]
    u = np.column_stack((c,s))
    v = np.column_stack((-s,c))
    axes = np.stack((u[i], v[i], u[j], v[j]),axis=1)
    derivs = np.stack((v[i],-u[i],v[j],-u[j]),axis=1)
    signed = np.einsum('nk,nak->na', d, axes)
    k = np.argmax(abs(signed),axis=1)
    r = np.arange(len(i))
    h = signed[r,k]
    delta = a[j]-a[i]
    C,S = np.cos(delta), np.sin(delta)
    other = .5*(abs(C)+abs(S))
    deriv = .5*(-S*np.sign(C)+C*np.sign(S))
    pen = np.maximum(0, .5+other+MARGIN-abs(h))
    weight = 2*pen
    energy += float(np.dot(pen,pen))
    peak = max(peak,float(np.max(pen)))
    W = weight*np.sign(h)
    gd = -W[:,None]*axes[r,k]
    rot = -W*np.einsum('nk,nk->n',d,derivs[r,k])
    gx,gy = gd.T
    for component, g in ((0,gx),(1,gy)):
        grad[:,component] += np.bincount(j,weights=g,minlength=len(p))
        grad[:,component] -= np.bincount(i,weights=g,minlength=len(p))
    grad[:,2] += np.bincount(i,weights=-weight*deriv+np.where(k<2,rot,0),minlength=len(p))
    grad[:,2] += np.bincount(j,weights= weight*deriv+np.where(k>=2,rot,0),minlength=len(p))
    return energy,grad.ravel(),peak

def optimize(coords,L,iterations):
    def fun(z):
        f,g,_=residual(z,L)
        return f,g
    r=minimize(fun,coords.ravel(),jac=True,method='L-BFGS-B',
        options=dict(maxiter=iterations,ftol=1e-18,gtol=1e-10,maxls=40))
    return r.x.reshape(-1,3),r.nit,residual(r.x,L)[::2]

def repair_uniform(p):
    """Expand center distances enough to separate all nearby pairs."""
    q = p.copy()
    xy, a = q[:, :2], q[:, 2]
    i,j = cKDTree(xy).query_pairs(2.01,output_type='ndarray').T
    if len(i):
        d = xy[j]-xy[i]
        u = np.column_stack((np.cos(a),np.sin(a)))
        v = np.column_stack((-u[:,1],u[:,0]))
        axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
        support=.5*(1+abs(np.cos(a[j]-a[i]))+abs(np.sin(a[j]-a[i])))
        sep=np.max(abs(np.einsum('nk,nak->na',d,axes)),axis=1)
        if np.any(sep<1e-12):
            return q,None
        scale=max(1.,np.max((support+MARGIN)/sep))
        center=xy.mean(axis=0)
        q[:,:2]=center+(xy-center)*scale
    l,b,r,t=bounds(q.tolist())
    return q,max(r-l,t-b)

def repair_fixed_axis(p):
    """Minimize side with frozen angles and the best current separation axis per pair."""
    xy,a = p[:,:2],p[:,2]
    n=len(p)
    i,j = cKDTree(xy).query_pairs(2.3,output_type='ndarray').T
    u=np.column_stack((np.cos(a),np.sin(a)))
    v=np.column_stack((-u[:,1],u[:,0]))
    axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    signed=np.einsum('nk,nak->na',xy[j]-xy[i],axes)
    idx=np.argmax(abs(signed),axis=1)
    r=np.arange(len(i))
    direction=np.sign(signed[r,idx])[:,None]*axes[r,idx]
    support=.5*(1+abs(np.cos(a[j]-a[i]))+abs(np.sin(a[j]-a[i])))
    count=len(i)
    D=2*n
    w=np.repeat(.5*(abs(u[:,0])+abs(u[:,1]))+MARGIN,2)
    ri=np.r_[np.repeat(r,4),np.repeat(count+np.arange(D),2)]
    ci=np.r_[np.column_stack((2*i,2*i+1,2*j,2*j+1)).ravel(),
             np.column_stack((np.arange(D),np.repeat(D,D))).ravel()]
    val=np.r_[np.column_stack((direction,-direction)).ravel(),np.tile([1,-1],D)]
    A=coo_matrix((val,(ri,ci)),shape=(count+D,D+1)).tocsr()
    # With +/- .18 movement per coordinate, no omitted pair can close
    # from 2.3 center distance to sqrt(2), the maximum possible touch distance.
    z=xy.ravel()
    result=linprog(np.r_[np.zeros(D),1],A_ub=A,b_ub=np.r_[-support-MARGIN,-w],
        bounds=list(zip(np.maximum(w,z-.18),z+.18))+[(0,None)],method='highs',
        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not result.success:
        return p,None
    q=p.copy()
    q[:,:2]=result.x[:-1].reshape(-1,2)
    l,b,r,t=bounds(q.tolist())
    return q,max(r-l,t-b)

def check(p):
    rows = [tuple(repr(float(v)) for v in x) for x in p]
    results = [verify((len(rows),rows)),
               verify((len(rows),[tuple(repr(float(v)) for v in rr) for rr in rows]))]
    if all(r[2] is not None for r in results):
        return rows,max(float(r[2]) for r in results)
    return None,None

def start(k,vacancy,L,seed):
    rng=np.random.default_rng(seed)
    xx,yy = np.meshgrid(np.arange(k),np.arange(k))
    loc=np.column_stack((xx.ravel(),yy.ravel()))
    if vacancy == 'staggered':
        r=k//2-3+np.arange(6)
        drop=r*k+(r*3+(k//2))%k
    elif vacancy == 'diagonal':
        r=k//2-3+np.arange(6)
        drop=r*k+r
    elif vacancy == 'corners':
        drop=[0,1,k-1,k*(k-1),k*k-2,k*k-1]
    elif vacancy == 'annulus':
        drop=[1,2*k-1,4*k-1,(k-1)*k+k-2,(k-3)*k,(k-5)*k]
    else:
        drop=rng.choice(len(loc),6,replace=False)
    loc=np.delete(loc,drop,axis=0)
    xy=.5+loc*(L-1)/(k-1)+rng.normal(0,.018,size=loc.shape)
    a=rng.normal(0,.035,size=len(xy))
    # Seed angles coherently in the four outer bands, not an incumbent crop.
    if vacancy=='annulus':
        x,y=loc.T
        a += .10*( (x>=k-3).astype(float)-(x<3).astype(float)
                  +(y<3).astype(float)-(y>=k-3).astype(float))
    return np.column_stack((xy,a))

def control(baseline, rng):
    n5 = next(np.asarray(r,float) for n,r in groups(baseline) if n==5)
    l,b,r,t=bounds(n5)
    n5[:,:2] += [(2.715-(r-l))/2-l,(2.715-(t-b))/2-b]
    p=n5+rng.normal(0,.01,n5.shape)
    d=rng.normal(0,1,p.shape).ravel()
    f,g,_=residual(p.ravel(),2.715)
    h=1e-7
    harmonic=(residual(p.ravel()+h*d,2.715)[0]-residual(p.ravel()-h*d,2.715)[0])/(2*h)
    if abs(harmonic-d@g)>1e-7: raise AssertionError((f,harmonic,d@g))
    q,steps,(_,peak)=optimize(p,2.715,450)
    _, side=check(q)
    if side is None or side>=2.715: raise AssertionError((steps,peak,side))
    return {'size':5,'verified_side':side,'nit':steps,'directional_gradient_error':abs(harmonic-d@g)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--restarts',type=int,default=3)
    parser.add_argument('--iterations',type=int,default=650)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,offers=[],{}
    ctl=control(args.baseline,np.random.default_rng(885))
    print(ctl,flush=True)
    for k,L in [(16,15.9827),(17,16.9838)]:
        n=k*k-6
        for arm in ('diagonal','staggered','annulus','corners','random'):
            for seed in range(args.restarts):
                p,it,(loss,peak)=optimize(start(k,arm,L,seed),L,args.iterations)
                row={'n':n,'L':L,'arm':arm,'seed':seed,'nit':it,'loss':loss,'peak_residual':peak}
                q,bbox=repair_uniform(p)
                row['uniform_repair_boundary_side']=bbox
                r,lp_side=repair_fixed_axis(p)
                row['fixed_axis_lp_side']=lp_side
                if lp_side is not None and (bbox is None or lp_side<bbox):
                    q,bbox=r,lp_side
                if bbox is not None and bbox < k-1e-7:
                    rs,side=check(q)
                    row['v20_verified_side']=side
                    if side is not None and side<k-1e-7 and (n not in offers or side<offers[n][0]):
                        offers[n]=side,rs
                records.append(row)
                print(row,flush=True)
    save_candidates(args.out/'offers.csv',{n:v[1] for n,v in offers.items()})
    report={'baseline_sha256':hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
            'control':ctl,'runs':records,'verified_offers':{n:v[0] for n,v in offers.items()}}
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
