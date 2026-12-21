"""Measure symmetric vs complementary E2 descent on a frozen FeMoCo checkpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from joint_quantized import forward,reverse,row_merit
from quantized_pursuit import PairBasis,read_target
from coupled_retract import gram,x_from
from irreducible_bound import full_symmetry

def grad(R,X,u,w,p,tape,edges):
    g=4*(X.reshape(-1,len(R))@R).reshape(X.shape)
    A=p.unpack(w@g)
    orbital=2*(A@u[...,None])[...,0]
    return reverse(orbital.reshape(-1,p.n),tape,edges)

def test():
    p=PairBasis(4);rng=np.random.default_rng(8644)
    edges=np.array([[0,1],[0,2],[0,3]])
    r,b,c=2,4,3
    a=rng.uniform(size=(r*b,3));w=rng.normal(size=(r,b,c))*.15
    H=rng.normal(size=(10,10));H=H.T@H
    u0,tape=forward(a,edges,p.n);u=u0.reshape(r,b,p.n)
    R=gram(x_from(u,w,p))-H;S=full_symmetry(R,p)
    G=grad(S,x_from(u,w,p),u,w,p,tape,edges)
    d=rng.normal(size=G.shape);d/=np.linalg.norm(d)
    def f(A):
        z,_=forward(A,edges,p.n)
        return np.linalg.norm(full_symmetry(gram(x_from(z.reshape(u.shape),w,p))-H,p))**2
    eps=5.e-6
    np.testing.assert_allclose((f(a+d*eps)-f(a-d*eps))/(2*eps),np.vdot(d,G),atol=2.e-8,rtol=2.e-5)

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('source',type=Path);q.add_argument('archive',type=Path);q.add_argument('output',type=Path)
    a=q.parse_args()
    test()
    H,p,_=read_target(a.source)
    d=np.load(a.archive,allow_pickle=False);w=d['w'];u=d['u'];edges=d['tree_edges'];r,b,c=w.shape
    table=d['actual'][p.n:].copy();m=1<<int(d['bits']);size=2*np.pi/m
    uv,tape=forward(table*size,edges,p.n)
    np.testing.assert_allclose(uv,u.reshape(-1,p.n),rtol=0.,atol=5.e-14)
    X=x_from(u,w,p);R=gram(X)-H;S=full_symmetry(R,p);C=R-S
    gA=grad(S,X,u,w,p,tape,edges);gB=grad(C,X,u,w,p,tape,edges)
    g=gA+gB
    da,db=tape[:2]
    strength=8.*np.square(w@X).sum(axis=-1).reshape(-1,1)*(da**2+db**2)+1.e-10
    med=np.median(strength[strength>1.e-8])
    pre=np.clip((med/np.maximum(strength,1.e-8))**.35,.30,4.)
    Aa=gA*np.sqrt(pre);Ba=gB*np.sqrt(pre)
    def cosine(v,w):
        return float(np.vdot(v,w)/(np.linalg.norm(v)*np.linalg.norm(w)+1.e-200))
    rows=[]
    for i,(l,k) in enumerate(zip(Aa.reshape(r,b,-1),Ba.reshape(r,b,-1))):
        rows.append(dict(group=i,cosine=cosine(l,k),sym_norm=float(np.linalg.norm(l)),
                         complement_norm=float(np.linalg.norm(k))))
    cos=cosine(Aa,Ba)
    aa=float(np.vdot(Aa,Aa));bb=float(np.vdot(Ba,Ba));ab=float(np.vdot(Aa,Ba))
    mix=float(np.clip((bb-ab)/max(1.e-100,aa+bb-2*ab),.15,.85))
    record=dict(E2_initial_Ha=float(np.linalg.norm(R)),totally_symmetric_initial_Ha=float(np.linalg.norm(S)),
                complement_initial_Ha=float(np.linalg.norm(C)),angle_gradient_preconditioned_cosine=cos,
                effective_sym_squared_loss_gradient_weight=mix,per_group=rows)
    del S,C
    merit_base=(w@X).reshape(r*b,-1)
    merit_resp=(w@(X.reshape(r*c,-1)@R).reshape(r,c,-1)).reshape(r*b,-1)
    sq_w=np.square(w).sum(axis=2).reshape(-1)
    phi=p.feature(u).reshape(r*b,-1)
    rec={}
    for tag,move in (('true_total',g),('sym_only',gA),('complement_only',gB),('balanced',mix*gA+(1.-mix)*gB)):
        direction=move*pre
        ids=np.argsort(np.abs(direction),axis=1)[:,-3:]
        rr=np.repeat(np.arange(len(table)),3); cc=ids.ravel()
        dr=-np.sign(direction[rr,cc]).astype(np.int64)
        qs=table[rr].copy()
        qs[np.arange(len(qs)),cc]=(qs[np.arange(len(qs)),cc]+dr)%m
        du=p.feature(reconstruct_u_vectors(qs/(m//2),edges))-phi[rr]
        mm=row_merit(du,merit_base[rr],merit_resp[rr],sq_w[rr],R)
        choices=[]; seen=set()
        for ix in np.argsort(mm,kind='stable'):
            if mm[ix]>=-1.e-11:break
            row=int(rr[ix])
            if row in seen:continue
            seen.add(row);choices.append(int(ix))
        best=(record['E2_initial_Ha'],0,R)
        offers=[]
        for k in sorted({min(x,len(choices)) for x in (8,32,128,512,1024,len(choices))}-{0}):
            ix=np.array(choices[:k]);tab=table.copy()
            tab[rr[ix],cc[ix]]=(tab[rr[ix],cc[ix]]+dr[ix])%m
            uu=reconstruct_u_vectors(tab/(m//2),edges).reshape(u.shape)
            res=gram(x_from(uu,w,p))-H
            err=float(np.linalg.norm(res))
            offers.append(dict(rows=k,E2_Ha=err))
            if err<best[0]:best=(err,k,res)
        E2,n,res=best
        si=full_symmetry(res,p)
        rec[tag]=dict(feasible_single_row_decreases=len(choices),combined_offers=offers,winning_rows=n,E2_Ha=E2,
                      symmetric_Ha=float(np.linalg.norm(si)),complement_Ha=float(np.linalg.norm(res-si)))
        print(tag,rec[tag],flush=True)
    sha=lambda p:sha256(p.read_bytes()).hexdigest()
    record.update(proposals=rec,known_answer='PASS symmetric squared-loss central difference',
                  archive_sha256=sha(a.archive),source_sha256=sha(a.source),
                  scope='Exact b7 decoded words, fixed weights, one offered geometry move on the frozen FeMoCo checkpoint; not official acceptance.')
    a.output.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
