"""Pose-free packing by shared weighted Voronoi (power) cells."""
import argparse, csv, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import save_rows
N=27
GRID=6.
REF=5.70710678119
GATE=GRID-.90*(GRID-REF)
NTRIAL=8
STEPS=14
P=4e-8
C=np.array(list(product([-.5,.5],repeat=2)))
def rot90(v):return np.stack((-v[...,1],v[...,0]),axis=-1)
def verts(a):
    s,c=np.sin(a),np.cos(a)
    u=np.c_[c,s]
    return C[None,:,:1]*u[:,None,:]+C[None,:,1:]*rot90(u)[:,None,:]
def setup(n):
    return np.where(~np.eye(n,dtype=bool))
def solve(c,rr,cc,v,b,bounds):
    A=coo_matrix((np.concatenate(v),(np.concatenate(rr),np.concatenate(cc))),
            shape=(sum(len(x)for x in b),len(bounds))).tocsc()
    ans=linprog(c,A_ub=A,b_ub=np.concatenate(b),bounds=bounds,method='highs',
       options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1})
    return ans.x if ans.success else None
def tile_lp(s,a,trust):
    n=len(s);D=4*n;I,J=setup(n);m=len(I)
    normal=s[J]-s[I]
    lens=np.linalg.norm(normal,axis=1)
    V=verts(a);dV=rot90(V)
    # (s_j-s_i) dot (tile_i_center+vertex_i) + w_j - w_i <= -pad.
    coeff=np.column_stack((2*I,2*I+1,2*n+I,3*n+I,3*n+J))
    value=np.concatenate((np.repeat(normal[:,None,:],4,axis=1),
          np.sum(normal[:,None,:]*dV[I],axis=2)[:,:,None],
          -np.ones((m,4,1)),np.ones((m,4,1))),axis=2)
    rr=np.repeat(np.arange(4*m),5);cc=np.repeat(coeff,4,axis=0).ravel()
    bound=-np.sum(normal[:,None,:]*V[I],axis=2).ravel()-P*np.repeat(lens,4)
    flat=V.ravel();tangent=dV.ravel()
    il=np.repeat(np.arange(n),8);di=np.tile([0,1],4*n)
    loc=2*il+di;angle=2*n+il
    lo_row=4*m+np.repeat(np.arange(8*n),2)
    lo_col=np.column_stack((loc,angle)).ravel()
    lo_val=np.column_stack((-np.ones(8*n),-tangent)).ravel()
    hi_row=4*m+8*n+np.repeat(np.arange(8*n),3)
    hi_col=np.column_stack((loc,angle,np.full(8*n,D))).ravel()
    hi_val=np.column_stack((np.ones(8*n),tangent,-np.ones(8*n))).ravel()
    obj=np.r_[np.zeros(D),1.]
    limits=[(0,40)]*(2*n)+[(-trust,trust)]*n+[(0.,0.)]+[(None,None)]*(n-1)+[(np.sqrt(n)-.0001,40.)]
    out=solve(obj,[rr,lo_row,hi_row],[cc,lo_col,hi_col],[value.ravel(),lo_val,hi_val],
              [bound,flat-P,-flat-P],limits)
    if out is None:return None
    return np.c_[out[:2*n].reshape(n,2),a+out[2*n:3*n]],out[3*n:4*n],float(out[-1])
def site_lp(p,S,trust):
    n=len(S);D=3*n;I,J=setup(n);m=len(I)
    X=p[:,None,:2]+verts(p[:,2])
    A=S[J]-S[I];length=np.linalg.norm(A,axis=1)
    U=A/length[:,None]
    coeff=np.column_stack((2*I,2*I+1,2*J,2*J+1,2*n+I,2*n+J,np.full(m,D)))
    V=np.concatenate((-X[I],X[I],-np.ones((m,4,1)),np.ones((m,4,1)),np.repeat(length[:,None,None],4,axis=1)),axis=2)
    row0=np.repeat(np.arange(4*m),7)
    col0=np.repeat(coeff,4,axis=0).ravel()
    # Prevent collapsing two distinct cells into an arbitrary common site.
    r1=4*m+np.repeat(np.arange(m),4)
    c1=coeff[:,:4].ravel()
    v1=np.c_[U,-U].ravel()
    limits=[(p-trust,p+trust)for p in S.ravel()]+[(0.,0.)]+[(None,None)]*(n-1)+[(-2.2,2.2)]
    p=solve(np.r_[np.zeros(D),-1.],[row0,r1],[col0,c1],[V.ravel(),v1],[np.zeros(4*m),-.65*length],limits)
    if p is None:return S.copy(),None
    return p[:2*n].reshape(n,2),float(p[-1])
def verify_solution(p,s,w,L):
    n=len(p);i,j=setup(n)
    d=s[j]-s[i]
    ex=p[i,None,:2]+verts(p[:,2])[i]
    slack=w[i]-w[j]-np.einsum('pi,pki->pk',d,ex).max(1)
    q=float(np.min(slack/np.linalg.norm(d,axis=1)))
    v=multiroute(p)
    side=max(float(z['side'])for z in v.values()) if all(z['side']for z in v.values())else None
    assert q>-.5e-8,(n,L,q)
    return dict(cert=side,paths=v,min_plane_margin=q,L=L)
def seed(t):
    rng=np.random.default_rng(553170+t)
    if t%2==0:
        q=np.array([(i,j)for i in range(6)for j in range(6)],float)
        ix=rng.choice(len(q),N,replace=False)
        s=q[ix]+rng.normal(0,.14,(N,2))
    else:
        s=np.array([[-2.2,-2.2],[2.2,-2.2],[-2.2,2.2],[2.2,2.2]])
        while len(s)<N:
            x=rng.uniform(-2.45,2.45,(220,2))
            d=np.linalg.norm(x[:,None,:]-s[None,:,:],axis=2).min(1)
            s=np.r_[s,x[np.argmax(d):np.argmax(d)+1,:]]
    s-=s.mean(0)
    a=rng.uniform(-.72,.72,N)
    a[rng.uniform(0,1,N)<.45]=0.
    return s,a
def trial(xx):
    t,arm=xx
    S,a=seed(t)
    Z=tile_lp(S,a,0.)
    assert Z is not None
    p,w,L=Z
    output=verify_solution(p,S,w,L)
    record=dict(t=t,arm=arm,first=output,stages=[])
    best=(output['cert'] if output['cert'] is not None else 99.,p.copy())
    for it in range(STEPS):
        # Hope to make the convex partition survive a future contraction.
        q=p.copy()
        q[:,:2]=(.5*L+.985*(q[:,:2]-.5*L))
        trust=.23 if arm=='moving' else 0.
        SS,sl=site_lp(q,S,trust)
        movable=tile_lp(SS,p[:,2],(.18,.12,.08,.08)[it%4])
        exacts=[]
        if movable is not None:
            X,v,l=movable
            new=tile_lp(SS,X[:,2],0.)
            if new is not None:exacts.append(new)
        ref=tile_lp(SS,p[:,2],0.)
        if ref is not None:exacts.append(ref)
        if not exacts:continue
        X,v,l=min(exacts,key=lambda z:z[2])
        receipt=verify_solution(X,SS,v,l)
        delta=float(np.mean((SS-S)**2)**.5)
        if l<L+.055:
            p,w,L,S=X,v,l,SS
            receipt['accepted']=True
        else:
            receipt['accepted']=False
        receipt.update(step=it,site_trust=trust,virtual_min_margin=sl,
                       rms_site_motion=delta)
        record['stages'].append(receipt)
        if receipt['cert'] is not None and receipt['cert']<best[0]:best=(receipt['cert'],X.copy())
    record['best']=best[0]
    return record,best
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(n=N,grid=GRID,sealed_scalar=REF,goal=GATE,archive_coordinates=False,starts=NTRIAL,alter_rounds=STEPS,
               report='Initial, frozen weight-site control, exact LP cell certifier; no ordinary refinement.')
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    s=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
    q,w,L=tile_lp(s,np.zeros(4),0.)
    control=verify_solution(q,s,w,L)
    assert control['cert'] is not None and control['cert']<2.00001
    save_rows(o/'control.csv',q)
    report=dict(configuration=spec,control=control,runs=[],best={})
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,cand in pool.map(trial,[(t,k)for t in range(NTRIAL)for k in ('fixed','moving')]):
            k=record['arm'];report['runs'].append(record)
            print(record['t'],k,record['first']['cert'],cand[0],flush=True)
            L,p=cand
            if L<report['best'].get(k,99.):
                report['best'][k]=L
                save_rows(o/f'{k}_best.csv',p)
            (o/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    wins=[(L,k)for k,L in report['best'].items()if L<REF-1e-8]
    if wins:
        L,k=min(wins);(o/'offer_27.csv').write_bytes((o/f'{k}_best.csv').read_bytes())
if __name__=='__main__':main()
