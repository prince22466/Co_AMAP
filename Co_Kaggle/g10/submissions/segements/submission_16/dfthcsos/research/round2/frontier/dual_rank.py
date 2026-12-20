#!/usr/bin/env python3
"""FeMoCo coupling between B and required chemistry covariance rank.

Given a certified symmetric positive semidefinite orbital probe P and a fit
whose per-channel matrices have rank<=B, <G_fit,W_B(P)> <= 0. The best
unconstrained PSD rank-k approximation to G_target - t W_B(P) gives a
computable Lagrangian lower bound on both constraints jointly.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.linalg import eigvalsh
from shape_congruence import data


def test_synthetic():
    # Build actual PBS allowed X matrices and assert both the pair permutation
    # convention and every tested dual inequality against exact residuals.
    rng=np.random.default_rng(42)
    n=6; B=3; K=5
    i,j=np.tril_indices(n)
    ns=np.where(i==j,1.,np.sqrt(2.))
    u=rng.normal(size=(K,n,B))
    coeff=rng.normal(size=(K,B))
    X=(u*coeff[:,None,:])@u.transpose(0,2,1)
    f=X[:,i,j]*ns
    Gfit=f.T@f
    P0=rng.normal(size=(n,n))
    P=P0@P0.T; P/=np.linalg.norm(P)
    D=.5*(P[i[:,None],i[None,:]]*P[j[:,None],j[None,:]]+
          P[i[:,None],j[None,:]]*P[j[:,None],i[None,:]])
    D*=ns[:,None];D*=ns[None,:]
    v=P[i,j]*ns
    W=np.outer(v,v)-B*D
    direct=sum(np.trace(P@x)**2-B*np.trace(P@x@P@x) for x in X)
    np.testing.assert_allclose(np.sum(Gfit*W),direct,rtol=1e-12)
    assert direct<=1e-9
    noise=rng.normal(size=Gfit.shape)
    H=Gfit+.02*(noise+noise.T)
    true=np.linalg.norm(Gfit-H)**2
    for t in (0.,.04,.2):
        spec=eigvalsh(H-t*W)
        lower=np.sum(spec[spec<0]**2)+np.sum(spec[spec>=0][:-K]**2)
        lower+=2*t*np.sum(H*W)-t*t*np.sum(W**2)
        assert lower<=true+1e-9,(t,lower,true)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--g10',type=Path,required=True)
    arg.add_argument('--fcidump',type=Path,required=True)
    arg.add_argument('--probes',type=Path,required=True)
    arg.add_argument('--out',type=Path,required=True)
    a=arg.parse_args()
    test_synthetic()
    n,i,j,ns,H,Hp=data(a.g10,a.fcidump)
    del Hp
    out=[]
    for B in (10,11):
        v=np.load(a.probes,allow_pickle=False)[f'B{B}']
        p=np.zeros((n,n));p[i,j]=v/ns;p[j,i]=v/ns
        # Construct PSD probe confirmable as L L^T, even if eigensolver
        # interpolation of numerical output lists tiny negative eigenvalues.
        d,u=np.linalg.eigh(p); L=u*np.sqrt(np.maximum(d,0)); p=L@L.T
        v=p[i,j]*ns
        D=.5*(p[i[:,None],i[None,:]]*p[j[:,None],j[None,:]]+
              p[i[:,None],j[None,:]]*p[j[:,None],i[None,:]])
        D*=ns[:,None];D*=ns[None,:]
        W=np.outer(v,v)-B*D
        cross=float(np.sum(H*W));norm2=float(np.sum(W**2))
        tests=[]
        for t in (0.,.0004,.0008,.0012,.0016,.002,.0028,.0036):
            w=eigvalsh(H-t*W,check_finite=False)
            neg=np.linalg.norm(w[w<0])**2
            
            pos=w[w>0]
            # rank k leaves positive spectrum below largest k. Construct
            # squared spectral residual, retaining all negative directions.
            errors=np.r_[np.cumsum(pos**2)[::-1],0.] + neg
            dual=errors+2*t*cross-t*t*norm2
            feasible=np.flatnonzero(dual <= .020**2)
            cond_min=int(feasible[0]) if len(feasible) else None
            selected=set((289,290,295,300,305,310,320))
            if cond_min is not None and cond_min > 0:
                selected.update((cond_min-1,cond_min))
            row=dict(t=t,minimum_conditional_rank=cond_min,mha_lower_bound={
                str(k):float(np.sqrt(max(dual[k],0))*1000) for k in sorted(selected)})
            print(f"B={B:d}, t={t:.4f}, rank required={cond_min}, floor at 290={row['mha_lower_bound']['290']:.5f} mHa",flush=True)
            tests.append(row)
        out.append(dict(B=B,trace_cross=cross,norm_squared=norm2,tests=tests,
                        best_rank=max([v['minimum_conditional_rank'] for v in tests if v['minimum_conditional_rank'] is not None])))
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
