"""n115: whole-box, equal-material mass transport from owned dense atlases."""
import argparse, csv, hashlib, io, json, math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp, minimize
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.stats import qmc
from autoresearch.common.geometry import bounds, save_candidates
from autoresearch.common.score_official import verify
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import scaled_loss
TARGET=115
WIDTHS=(10.999999,10.992)
DONORS=(109,110)
TRIALS=3
CYCLES=6
CAPACITY=16
MOVABLE_MIN=111
MAX_PEAK=.14
MAX_SQUARE_SUM=.18
CONTACT_SLOP=5e-8
S13="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def donors(path):
    d={}
    with path.open(newline='',encoding='utf-8-sig')as f:
        for r in csv.DictReader(f):
            n=int(r['n'])
            if n>110:break
            if n not in DONORS:continue
            R=d.setdefault(n,[])
            assert int(r['square_id'])==len(R)
            R.append(tuple(r[k]for k in ('x','y','angle')))
            if n==110 and len(R)==110:break
    assert {n:len(r)for n,r in d.items()}=={109:109,110:110}
    return d
def wrap(a):
    return (a+np.pi/4)%(np.pi/2)-np.pi/4
def wrap_diff(a,b):
    return wrap(a-b)
def credit(a):
    u=abs(wrap(a));v=np.cos(u)+np.sin(u);return (v-1)/(v+1)
def clamp(p,W):
    q=p.copy()
    h=(abs(np.sin(q[:,2]))+abs(np.cos(q[:,2])))*.5
    q[:,:2]=np.clip(q[:,:2],h[:,None]+2e-6,W-h[:,None]-2e-6)
    return q
def grid64(N,seed):
    return qmc.Halton(d=2,scramble=True,seed=seed).random(N)-.5
def material(donor,W,tr):
    """Samples are distributed within legal source square interiors only."""
    p=donor.copy();X=bounds(p);w=X[2]-X[0];h=X[3]-X[1]
    p[:,:2]-=[(X[0]+X[2])/2,(X[1]+X[3])/2];p[:,:2]+=W*.5
    p[:,2]=wrap(p[:,2])
    if tr==2:
        # Relabel angular population by a D4 reflection only.
        p[:,0]=W-p[:,0];p[:,2]*=-1.
    m=CAPACITY*TARGET
    amounts=np.full(len(p),m//len(p))
    rng=np.random.default_rng(815899+654029*tr+17145*len(p))
    amounts[rng.permutation(len(p))[:m%len(p)]]+=1
    i=np.repeat(np.arange(len(p)),amounts)
    pts=np.concatenate([grid64(int(z),tr*99851+345915+j*1907+len(p)) for j,z in enumerate(amounts)])
    theta=p[i,2]
    c,s=np.cos(theta),np.sin(theta)
    P=p[i,:2]+np.c_[c*pts[:,0]-s*pts[:,1],s*pts[:,0]+c*pts[:,1]]
    assert len(P)==m
    return p,P,theta,dict(donor_height=h,donor_width=w,min_samples_per_source_tile=int(amounts.min()),
                          max_samples_per_source_tile=int(amounts.max()))
def seed(p,P,T,W,tr):
    rng=np.random.default_rng(39275517+16123*tr+18793*len(p))
    if tr!=1:
        seed=p.copy()
        seed[:,:2]+=rng.normal(0.,(.018 if tr==0 else .045),size=(len(p),2))
    else:
        i=int(np.argmax(np.linalg.norm(P-W/2+.1,axis=1)))
        seed=np.c_[P[i:i+1]+.0001,T[i:i+1]]
    D=cKDTree(seed[:,:2]).query(P)[0]**2
    for _ in range(TARGET-len(seed)):
        i=int(np.argmax(D+.0004*rng.random(len(D))))
        seed=np.r_[seed,np.array([[*P[i],T[i]]])]
        D=np.minimum(D,np.sum((P-P[i])**2,axis=1))
    return clamp(seed,W)
def assign(q,P,theta,balanced):
    D=P[None,:,:]-q[:,None,:2]
    a=q[:,2];c,s=np.cos(a)[:,None],np.sin(a)[:,None]
    u,v=D[:,:,0]*c+D[:,:,1]*s,D[:,:,1]*c-D[:,:,0]*s
    cost=np.maximum(abs(u),abs(v))**2+.16*(u*u+v*v)+.075*np.sin(2*(theta[None,:]-a[:,None]))**2
    if balanced:
        slots,sites=linear_sum_assignment(np.repeat(cost,CAPACITY,axis=0))
        owner=np.empty(len(sites),dtype=int);owner[sites]=slots//CAPACITY
        assert np.all(np.bincount(owner,minlength=len(q))==CAPACITY)
    else:
        owner=np.argmin(cost,axis=0)
    return owner,cost[owner,np.arange(len(P))]
def update(q,P,B,owner,W):
    weight=np.bincount(owner,minlength=len(q));active=weight>0
    d=np.zeros((len(q),2))
    for k in (0,1):d[active,k]=np.bincount(owner,weights=P[:,k],minlength=len(q))[active]/weight[active]
    n=q.copy();n[active,:2]=.44*q[active,:2]+.56*d[active]
    u=np.bincount(owner,weights=np.cos(4*B),minlength=len(q));v=np.bincount(owner,weights=np.sin(4*B),minlength=len(q))
    ok=np.hypot(u,v)>.19*weight
    desired=.25*np.arctan2(v,u)
    n[ok,2]+= .43*wrap_diff(desired[ok],n[ok,2])
    n[:,2]=wrap(n[:,2])
    return clamp(n,W),weight
def gaps(p):
    ij=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=ij.T;z=p[j,:2]-p[i,:2];a,b=p[i,2],p[j,2]
    h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    def pg(t):
        c,s=np.cos(t),np.sin(t)
        return np.maximum(abs(c*z[:,0]+s*z[:,1]),abs(c*z[:,1]-s*z[:,0]))
    return ij,h-np.maximum(pg(a),pg(b))
def select(p):
    e,g=gaps(p);r=np.clip(g,0.,None)
    C=credit(p[:,2])
    links=e[g>2e-8]; n=len(p)
    G=coo_matrix((np.ones(2*len(links)),(np.repeat(np.arange(len(links)),2),links.ravel())),shape=(len(links),n)).tocsc()
    M=milp(-1.-.0003*C,integrality=np.ones(n),bounds=Bounds(0,1.),
           constraints=LinearConstraint(G,-np.inf,1.),options={'node_limit':256,'mip_rel_gap':0.,'threads':1})
    assert M.x is not None
    S=(np.rint(M.x).astype(bool))
    assert not np.any(S[links[:,0]]&S[links[:,1]])
    cg=float(C.sum())
    return S,dict(n=int(S.sum()),peaks=float(np.max(r,initial=0.)),sq=float(r@r),
                  overlapping_pairs=int(np.count_nonzero(g>CONTACT_SLOP)),pair_count=len(links),mip_status=int(M.status),
                  total_angular_credit=cg,selected_angular_credit=float(C[S].sum()),
                  selected_above_5deg=int(np.count_nonzero(abs(p[S,2])>=np.deg2rad(5))))
def routes(n,raw):
    s=io.StringIO();w=csv.writer(s);w.writerow(('x','y','angle'));w.writerows(raw);q=s.getvalue()
    parse=lambda t:[tuple(r[k]for k in ('x','y','angle'))for r in csv.DictReader(io.StringIO(t))]
    d={}
    for m,R in (
          ('decimal',raw),('python_float_repr',[tuple(repr(float(a))for a in x)for x in raw]),
          ('pandas_round_trip',parse(pd.read_csv(io.StringIO(q),float_precision='round_trip').to_csv(index=False))),
          ('pandas_default',parse(pd.read_csv(io.StringIO(q)).to_csv(index=False)))):
        n,score,loc,why=verify((n,R));d[m]=dict(side=loc,score=score,reason=why)
    return d
def exact(q,W,out,name):
    n=len(q);p=q.copy();p[:,:2]-=W/2
    for eps in (0.,5e-8,1.8e-7,1e-6):
        T=p.copy();T[:,:2]*=1+eps
        raw=[tuple(format(v,'.17g') for v in x)for x in T]
        verdict=routes(n,raw)
        if all(z['side']for z in verdict.values()):
            f=out/f'{name}_{n}.csv';save_candidates(f,{n:raw})
            return dict(n=n,side=max(float(z['side'])for z in verdict.values()),routes=verdict,
                csv=f.name,sha256=sha(f),center_expansion=eps)
    return dict(n=n,side=None,routes=verdict)
def run(t):
    n,don,W,tr=t
    p,P,B,meta=material(don,W,tr)
    initial=seed(p,P,B,W,tr)
    trace=[]
    for arm in ('unconstrained','equal_capacity'):
        q=initial.copy()
        records=[];states=[];pieces=[]
        required=TARGET-math.floor(W)*W
        for e in range(CYCLES+1):
            S,z=select(q)
            z.update(cycle=e,tilt_target=required,
                     passes=z['n']>=MOVABLE_MIN and z['peaks']<=MAX_PEAK and z['sq']<=MAX_SQUARE_SUM and z['total_angular_credit']>=required,
                     displacement_median=float(np.median(np.linalg.norm(q[:,:2]-initial[:,:2],axis=1))),
                     angles_changed_over_5deg=int(np.count_nonzero(abs(wrap_diff(q[:,2],initial[:,2]))>np.deg2rad(5))))
            states.append(q);pieces.append(q[S])
            if e<CYCLES:
                kind,loss=assign(q,P,B,arm=='equal_capacity')
                q,weight=update(q,P,B,kind,W)
                z.update(inventory_min=int(weight.min()),inventory_max=int(weight.max()),objective=float(loss.mean()))
            records.append(z)
        ix=max(range(len(records)),key=lambda j:(records[j]['n'],-records[j]['sq']))
        passing=[j for j,z in enumerate(records) if z['passes']]
        best=min(passing,key=lambda j:records[j]['sq'])if passing else None
        trace.append((dict(arm=arm,trace=records,best=ix,pass_stage=best), pieces[ix], None if best is None else states[best]))
    return n,W,tr,meta,trace
def postfit(z,W,budget):
    u=np.ones(len(z));calls=0
    def f(t):
        nonlocal calls
        calls+=1
        e,g,p=scaled_loss(t,W,u);return e,g
    r=minimize(f,z.ravel(),jac=True,method='L-BFGS-B',
        options=dict(maxiter=budget,maxfun=2*budget,gtol=4e-10,ftol=1e-17,maxls=38))
    q=r.x.reshape(-1,3)
    return q,dict(calls=calls,nit=int(r.nit),energy=float(r.fun))
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(exist_ok=True,parents=True);assert sha(z.baseline)==S13
    spec=dict(target=TARGET,widths=WIDTHS,owned_donors=DONORS,trials_per_width_donor=TRIALS,matched_cycles=CYCLES,
              exact_capacity_per_site=CAPACITY,min_verified_partial=MOVABLE_MIN,peak_gate=MAX_PEAK,sq_gate=MAX_SQUARE_SUM,
              source_only_tiles_used=True,target_pose_opened=False,max_cpus=2)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    s=donors(z.baseline)
    src={n:routes(n,r)for n,r in s.items()}
    for n,r in src.items():assert r['decimal']['side'] is not None
    # S13 n109 has a known fragile pandas-default CSV route. Keep its ownership
    # input byte-identical; prove a separately guarded physical source as well.
    hardened={}
    for n,r in s.items():
        p=np.asarray(r,float);p[:,:2]*=1+5e-8
        hardened[n]=routes(n,[[format(x,'.17g') for x in v]for v in p])
        assert all(q['side']for q in hardened[n].values())
    J=[(n,np.array(s[n],float),W,j)for n,W,j in product(DONORS,WIDTHS,range(TRIALS))]
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(run,J))
    overall=dict(spec=spec,own_source=src,source_hardened_shadow=hardened,runs=[],postfit=[])
    for n,W,j,meta,trace in R:
        rr=[]
        for r,p,z in trace:
            arm=r['arm'];exact_result=exact(p,W,D,f'n{n}_{W}_{j}_{arm}')
            r['physical_witness']=exact_result
            if exact_result['side'] is not None:assert exact_result['side']<W
            rr.append(r)
        overall['runs'].append(dict(n=n,width=W,trial=j,material=meta,arms=rr))
    (D/'receipt.json').write_text(json.dumps(overall,indent=2)+'\n')
    for W in WIDTHS:
        C=[(n,j,z,r['trace'][r['pass_stage']]['sq']) for n,w,j,m,T in R if w==W for r,p,z in T if
               r['arm']=='equal_capacity' and z is not None and r['pass_stage'] is not None]
        if not C: continue
        n,j,q,e=min(C,key=lambda r:r[-1])
        S,_=select(q)
        cert=exact(q[S],W,D,f'gated_subset_{W}')
        if cert['side'] is None or cert['side']>=W or cert['n']<MOVABLE_MIN:continue
        q,info=postfit(q,W,1650)
        info.update(n=n,trial=j,width=W,witness=exact(q,W,D,f'final115_{W}'))
        overall['postfit'].append(info)
        (D/'receipt.json').write_text(json.dumps(overall,indent=2)+'\n')
if __name__=='__main__':main()
