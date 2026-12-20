#!/usr/bin/env python3
"""FeMoCo-only necessary lower bound on B from rank and congruence contractions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh


def data(g10, fc):
    sys.path.insert(0,str(g10/"competition_material/google-verifiable-quantum-circuit-compilation"))
    from dfthcsos.scoreinfra.reference import check_fcidump, load_reference, load_fixed_shifts
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
    ref = load_reference(check_fcidump(fc))
    n = ref["orbitals"]
    s = symmetric_from_lower(load_fixed_shifts()["Hsym_lower"],n).astype(np.float64)
    tei = ref.pop("tei")
    i,j = np.tril_indices(n)
    ns = np.where(i==j,1.,np.sqrt(2.))
    def h(p,q,r,z):
        return tei[p,q,r,z] + .5*(s[p,q]*(r==z)+s[r,z]*(p==q))
    x,y,a,b=i[:,None],j[:,None],i[None,:],j[None,:]
    cm=h(x,y,a,b)*ns[:,None]*ns[None,:]
    # The normalized symmetric-pair basis of the reshuffle (p,r)/(q,s).
    rs=(h(x,a,y,b)+h(x,b,y,a))*ns[:,None]*ns[None,:]*.5
    del tei
    return n,i,j,ns,cm,rs


def direct(hg,hs,n,i,j,ns,out):
    eye=(i==j).astype(float)
    An=float(eye@hg@eye);Bz=float(eye@hs@eye)
    eps=.020
    def from_v(v,k):
        p=np.zeros((n,n));p[i,j]=v/ns;p[j,i]=v/ns
        An=float(v@hg@v); Bz=float(v@hs@v)
        trace2=float(v@v)
        p2=p@p;trace4=float(np.sum(p2*p2))
        stencil=np.sqrt(trace2**2+.5*k*k*(trace2**2+trace4)-2*k*trace4)
        lower=An-k*Bz-eps*stencil
        return float(lower),{"An":An,"Bz":Bz,"trace2":trace2,"trace4":trace4,
                            "probe_norm":float(stencil),"margin":float(lower),
                            "minimum_P_eigenvalue":float(np.linalg.eigvalsh(p)[0])}
    def psd(v):
        p=np.zeros((n,n));p[i,j]=v/ns;p[j,i]=v/ns
        w,u=eigh(p,check_finite=False)
        # PSD reconstructs as a Gram factor; numerical negative spectra of
        # tiny (<1e-14) magnitude are not physical negative eigenvalues.
        p=(u*np.maximum(0.,w))@u.T
        vv=p[i,j]*ns
        a=np.linalg.norm(vv)
        return vv/a if a > 1e-14 else eye/np.linalg.norm(eye)
    ii=np.flatnonzero(i==j)
    ag=hg[np.ix_(ii,ii)];bg=hs[np.ix_(ii,ii)]
    def diagonal(k):
        d=ag-k*bg
        x=eye[ii]/np.linalg.norm(eye)
        def negative_obj(v):
            trace2=float(v@v); trace4=float((v**4).sum())
            err2=(1+.5*k*k)*trace2**2+(.5*k*k-2*k)*trace4
            err=np.sqrt(max(1e-100,err2))
            y=d@v
            graderr=(2*(1+.5*k*k)*trace2*v+2*(.5*k*k-2*k)*v**3)/err
            return float(-v@y+eps*err), -2*y+eps*graderr
        constraints=[dict(type="eq",fun=lambda u: float(u@u-1.),jac=lambda u:2*u)]
        fit=minimize(negative_obj,x,jac=True,bounds=[(0.,1.) for _ in range(n)],constraints=constraints,
                     method="SLSQP",options={"maxiter":200,"ftol":1e-12})
        v=np.zeros(len(i));v[ii]=np.maximum(fit.x,0)
        return v/np.linalg.norm(v)
    def full_psd(k,v0):
        v=v0.copy();m=hg-k*hs; f,stats=from_v(v,k)
        for t in range(120):
            P=np.zeros((n,n));P[i,j]=v/ns;P[j,i]=v/ns
            hv=2*(m@v)
            tr2=stats["trace2"];dn=stats["probe_norm"]
            hv-=eps*(2*(1+.5*k*k)*tr2*v+2*(.5*k*k-2*k)*(P@P@P)[i,j]*ns)/dn
            hv-=v*(v@hv)
            s=np.linalg.norm(hv)
            if s<1e-11:
                break
            hv/=s
            for dt in (0.25,.125,.0625,.03125,.015625,.0078125,.00390625,.001953125,.0009765625,.00048828125):
                vv=psd(v+dt*hv)
                ff,ss=from_v(vv,k)
                if ff>f+1e-10:
                    v=vv;f=ff;stats=ss;break
            else:
                break
        return v,f,stats
    search=[]
    saved_probes={}
    best_positive=None
    for k in range(8,24):
        dg=diagonal(k)
        di,dd=from_v(dg,k)
        v,ff,fs=full_psd(k,dg)
        search.append(dict(B=k,identity=from_v(eye,k)[1],diagonal=dd,full=fs))
        saved_probes[f"B{k}"]=v
        print(k, "identity",round(search[-1]["identity"]["margin"],10),"diagonal",round(di,10),
              "full",round(ff,10),flush=True)
        if ff>0:
            best_positive=(k,v,fs)
        elif k>=11:
            break
    np.savez_compressed(out.with_suffix(".probes.npz"), **saved_probes)
    if best_positive is not None:
        k,v,stats=best_positive
        P=np.zeros((n,n));P[i,j]=v/ns;P[j,i]=v/ns
        w,u=eigh(P,check_finite=False)
        L=u*np.sqrt(np.maximum(0.,w))
        P=L@L.T;f,stats=from_v(P[i,j]*ns,k)
        np.savez_compressed(out.with_suffix(".witness.npz"),L=L,k=k)
        best_summary=dict(k=k,minimum_B=k+1,statistics=stats)
    else:
        best_summary=None
    return {"scope":"Necessary FeMoCo bound; not a viable factorization or oracle",
            "identity_contraction":[An,Bz],"search":search,"max_excluded":best_summary}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10",type=Path,required=True)
    p.add_argument("--fcidump",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    n,i,j,ns,cm,rs=data(a.g10,a.fcidump)
    a.out.write_text(json.dumps(direct(cm,rs,n,i,j,ns,a.out),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
