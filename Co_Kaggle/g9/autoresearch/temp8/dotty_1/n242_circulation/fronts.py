"""Simultaneous true-unit multi-insertion using coupled contact-network circulation."""
import argparse, hashlib, itertools, json, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact,shear
from autoresearch.temp8.dotty_1.n242_active.active import BASE,repair
from autoresearch.temp8.dotty_1.n242_active.audit import cores
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak

LIMIT=15.99995
CAP=.55
DSEP=3.25
INITIAL=.30
PRELIM=16.09
PREIT=380
MAXSIDE=16.119
MAXRAW=.018
WSEQ=(16.042,16.018,LIMIT,LIMIT)
ITSEQ=(420,500,680,820)
ARMS=('coupled','front_sealed','direct')
MAXBANK=10
MAXCASES=2
SEED=82424363

def jd(v):
    return json.dumps(v,indent=2,allow_nan=False)+'\n'

def preselect(P,k):
    basis=shear.find(P,LIMIT,MAXBANK,span=1.48)
    seats=np.array([r[1] for r in basis])
    if len(seats)==0:return basis,[]
    cc=shear.clearance(P,seats,LIMIT)
    C=[]
    for I in itertools.combinations(np.flatnonzero(cc>=CAP),k):
        q=seats[list(I)];D=np.linalg.norm(q[:,None,:2]-q[None,:,:2],axis=2)
        d=float(D[np.triu_indices(k,1)].min())if k>1 else 0
        if d<DSEP:continue
        X=np.r_[P,q];z,_,p=phys(X,LIMIT)
        if p>INITIAL:continue
        C.append((z+.07*p+1e-4/(d+.1),tuple(map(int,I)),q,
            dict(ids=tuple(map(int,I)),sides=cc[list(I)].tolist(),min_front_dist=d,true_initial_peak=p,true_initial_energy=z)))
    C.sort(key=lambda t:(t[0],t[1]))
    return basis,[(q,z)for _,I,q,z in C[:MAXCASES]]

def phys(X,W):
    return shear.value(X,np.ones(len(X)),np.zeros(len(X)),W)

def graph(P,q,arm):
    n=len(P);A=cKDTree(P[:,:2]).query_pairs(1.48,output_type='ndarray')
    # Exact current signed gap, no face preferences/constraints imposed later.
    E,pen=gaps(P);idx={tuple(z):float(g) for z,g in zip(E,pen)}
    G=np.array([idx.get(tuple(a),-.19)for a in A])
    mask=G>=-.128;A=A[mask];G=G[mask]
    i,j=A.T
    nearest=np.argmin(((P[:,None,:2]-q[None,:,:2])**2).sum(2),axis=1)
    w=np.exp(np.minimum(G,0.)/.074)
    x=w.copy();cut=nearest[i]!=nearest[j]
    if arm=='front_sealed':x[cut]=0
    row=np.r_[i,j];col=np.r_[j,i]
    S=coo_matrix((np.r_[x,x],(row,col)),shape=(n,n)).tocsr()
    # Wall losses resist outward flow along their own normal coordinates.
    t=P[:,2];h=.5*(abs(np.cos(t))+abs(np.sin(t)))
    guard=.5*LIMIT-h[:,None]-abs(P[:,:2])
    pin=.08+.72*np.exp(-np.maximum(guard,0.)/.115)
    return diags(np.asarray(S.sum(1)).ravel())-S, pin, nearest,(i,j,w,cut)

def push(X,n,arm,step):
    P,q=X[:n],X[n:]
    if arm=='direct':return X.copy(),dict(applied=False)
    A,pin,part,edge=graph(P,q,arm)
    span=18.
    # Distinct signed stress RHS for each entrant, walls excluded. Native loss
    # is true-square SAT throughout. Donor-donor forces cancel by subtraction.
    base=phys(P,span)[1][:,:2]
    F=np.stack([-phys(np.r_[P,q[a:a+1]],span)[1][:n,:2]+base for a in range(len(q))])
    U=np.zeros_like(F)
    for k in (0,1):
        U[:,:,k]=spsolve((A+diags(pin[:,k])).tocsc(),F[:,:,k].T).reshape((n,len(q))).T
    # identical amplitude and merit rule for the sealed and coupled arms
    V=U.sum(0)
    mag=np.linalg.norm(V,axis=1)
    if mag.max()<1e-12:return X.copy(),dict(applied=False)
    V*=min((.18 if step==0 else .094)/mag.max(),(.059 if step==0 else .038)/np.sqrt(np.mean(mag**2)))
    probe=[]
    for s in (.50,.75,1.):
        T=X.copy();T[:n,:2]+=s*V
        loss,_,high=phys(T,PRELIM if step==0 else WSEQ[0])
        probe.append((loss+.045*high,s,T))
    # No persistence or branch penalties in L-BFGS; stress proposes a new seed.
    _,s,T=min(probe,key=lambda v:v[0])
    i,j,w,cut=edge;x=np.linalg.norm(s*V,axis=1);nc=contact(T[:n]);old=contact(P)
    d=dict(applied=True,step_scale=s,long_displacement=int((x>.012).sum()),max_drift=float(x.max()),
           rms_drift=float(np.sqrt(np.mean(x*x))),edges_geometric=len(i),cross_front_edges=int(cut.sum()),
           injected_sources=int((np.linalg.norm(F,axis=2)>1e-10).sum()),new_contacts=len(nc-old),lost_contacts=len(old-nc),
           cross_front_impulse=float(np.linalg.norm(U*(np.arange(len(q))[:,None]!=part[None,:])[:,:,None])/max(1e-12,np.linalg.norm(U))),
           front_partitions=[int((part==k).sum())for k in range(len(q))],energy_unpushed=phys(X,PRELIM if step==0 else WSEQ[0])[0],
           energy_pushed=phys(T,PRELIM if step==0 else WSEQ[0])[0])
    return T,d

def fit(X,W,m):
    def f(t):
        val,j,_=phys(t.reshape((-1,3)),W)
        return val,j.ravel()
    v=minimize(f,X.ravel(),method='L-BFGS-B',jac=True,options=dict(maxiter=m,maxfun=2*m,ftol=1e-18,gtol=4e-10,maxls=38))
    p=center(v.x.reshape((-1,3)));a,_,b=phys(p,W)
    return p,dict(nit=int(v.nit),nfev=int(v.nfev),raw_energy=a,raw_peak=b,W=W)

def alt_gate(P,R,info):
    return bool(R is not None and R[0]<MAXSIDE and info['raw_peak']<MAXRAW)

def calc(job):
    n,case,P,Q,ar=job
    X=np.r_[P,Q]
    x,dis=push(X,n,ar,0);x,st=fit(x,PRELIM,PREIT)
    R=repair(x)
    st['propagation']=dis
    st['relaxed_repair_side']=R[0] if R is not None else None
    if n==236:gate=True
    else:gate=alt_gate(x,R,st)
    r=dict(donor=n,case=case,arm=ar,preflight=st,passed_postfit_gate=gate,trace=[])
    best=R
    if gate:
        for i,(W,m) in enumerate(zip(WSEQ,ITSEQ)):
            if n==236:W=(15.986,15.955,15.952,15.952)[i]
            reb=None
            if i==0:x,reb=push(x,n,ar,1)
            x,a=fit(x,W,m);a['propagation']=reb
            candidate=repair(x)
            a['relaxed_repair_side']=None if candidate is None else candidate[0]
            r['trace'].append(a)
            if candidate is not None and (best is None or candidate[0]<best[0]):best=candidate
    return r,best

def held_control(P):
    # Sealed recovery: selected *using fixed regions + seed*; positions/bearings
    # deleted before the same production sampler, and never initialized from them.
    rng=np.random.default_rng(SEED)
    removed=[]
    for ctr in ([-4.,6.],[6.,-4.],[-3.,-4.]):
        d=np.linalg.norm(P[:,:2]-ctr,axis=1)
        ix=np.argsort(d)[:5]
        removed.append(int(rng.choice(ix)))
    H=np.delete(P,removed,axis=0)
    return H,removed

def diag(P):
    vals=[peak(P,a) for a in (0,1)]
    c=[cores(P,a)for a in (0,1)]
    return dict(polygon_peaks=[v['explicit_polygon_load']for v in vals],flat_depth=[t['max_flat_depth']for t in c],
        sixteen_sets=[t['detected_16_core_sets']for t in c],conditional_motion=[t['conditional_motion']for t in c])

def screen(args):
    n,p,k=args
    b,z=preselect(p,k)
    return (n,b,z)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);args=a.parse_args();D=args.out
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(strict_offer_below=16.,sources=[238,239,240],minimum_individual_frozen_side=CAP,
        min_distance_between_fronts=DSEP,maximum_initial_true_unit_penetration=INITIAL,preliminary_width=PRELIM,
        preliminary_iters=PREIT,max_preliminary_repaired_side=MAXSIDE,max_preliminary_peak=MAXRAW,paired_budget=ITSEQ,
        full_true_units_at_every_stage=True,same_all_free_loss_every_arm=True,
        changes='contact-graph anisotropic Dirichlet stress flow; matched disconnected fronts and direct no impulse',
        fixture_seed=SEED,sites_finite_lower_indications_only=True,num_workers=2)
    (D/'preregister.json').write_text(jd(spec));assert hashlib.sha256(args.baseline.read_bytes()).hexdigest()==BASE
    R={}
    for n,r in groups(args.baseline):
        if n>240:break
        if 238<=n<=240:R[n]=r
    P={n:center(np.asarray(r,float))for n,r in R.items()}
    for n in P:assert all(r['side']for r in routes(n,R[n]).values())
    H,drop=held_control(P[239])
    T={236:H,**P};K={236:3,238:4,239:3,240:2}
    shear.native(D)
    with ProcessPoolExecutor(max_workers=2)as pool:
        O=list(pool.map(screen,[(n,T[n],K[n])for n in T]))
        items=[]
        for n,b,c in O:
            print(n,'available',[(round(w,4),[round(v,3)for v in s])for w,s in b], 'admissible',[(r['ids'],r['true_initial_peak'])for _,r in c],flush=True)
            for i,(Q,r) in enumerate(c):
                if n==236 and i>0:continue
                for arm in ARMS:items.append((n,i,T[n],Q,arm))
        results=pool.map(calc,items)
        V=[]
        for r,v in results:
            if v is not None:
                W,S,method=v;name=f'donor{r["donor"]}_case{r["case"]}_{r["arm"]}'
                r.update(witness=exact(S,W,D,name),legalizer=method)
                if r['witness']['side'] is not None:
                    r['strict_pass']=bool(len(S)==242 and r['witness']['side']<16.)
                    r['projection']=diag(S)
            print(r['donor'],r['case'],r['arm'],'pre',r['preflight']['relaxed_repair_side'],'gate',r['passed_postfit_gate'],'post',r.get('witness',{}).get('side'),flush=True)
            V.append(r)
    doc=dict(spec=spec,source_routes={n:routes(n,r) for n,r in R.items()},held_control_removed_labels=drop,
        inlet_scan=[dict(donor=n,frozen_apertures=[(float(v),p.tolist())for v,p in b],preflight_layouts=[r for _,r in c])for n,b,c in O],runs=V)
    (D/'receipt.json').write_text(jd(doc))
if __name__=='__main__':main()
