"""Measure exact FeMoCo error when almost-diagonal spectral modes are put on cheap atoms."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh
from sparse_shape import pair_target, ERR


def sweep(t, diag, vectors, eigenvalues, rank):
    # The compact PSD rank truncation is an optimistic target, not a
    # DFTHC factorization or a proposal to alter the verifier Hamiltonian.
    x = np.sqrt(eigenvalues[-rank:])[:, None] * vectors[:, -rank:].T
    residual = x.T @ x - t
    raw_sq = np.square(residual).sum()
    xd, xo = x[:,diag], x[:,~diag]
    d, o = xd@xd.T, xo@xo.T
    eo = residual[np.ix_(~diag,~diag)]
    ec = residual[np.ix_(diag,~diag)]
    trace_d = float(np.trace(d))
    candidates = []
    best = None
    methods = [("top eigenvalue",None)]
    methods += [("diag_minus_offdiag",t) for t in (1,10,100,1000,10000)]
    methods += [("diag_to_offdiag",r) for r in (1e-8,1e-6,1e-4,1e-2)]
    for name,val in methods:
        if val is None:
            v = np.eye(rank)[:,::-1][:,:76]
        else:
            if name=="diag_minus_offdiag":
                _,v=eigh(d-val*o,subset_by_index=[rank-76,rank-1])
            else:
                _,v=eigh(d,o+val*np.eye(rank),subset_by_index=[rank-76,rank-1])
            v=v[:,::-1]
            v=np.linalg.qr(v,mode="reduced")[0]
        a,b=v.T@xd,v.T@xo
        aa,bb=a@a.T,b@b.T
        linear=np.cumsum(2*np.sum((a@ec)*b,axis=1)+np.sum((b@eo)*b,axis=1))
        selected = {}
        for k in range(1,len(a)+1):
            # Remove b from these k mode rows. The dd block is unchanged.
            # Cross blocks give 2*||A^T B||_F^2; oo gives ||B^T B||_F^2.
            delta_sq = (2*np.sum(aa[:k,:k]*bb[:k,:k])+
                        np.square(bb[:k,:k]).sum())
            err = float(np.sqrt(max(0.,raw_sq-2*linear[k-1]+delta_sq)))
            frac = float(np.trace(aa[:k,:k])/trace_d)
            if k in (1,4,8,12,16,22,32,48,64,76):
                selected[str(k)]={"error_2_ha":err,"fraction_diag_trace":frac}
            if err<=ERR and (best is None or frac>best[0]):
                best=(frac,name,val,k,err,a[:k].copy(),b[:k].copy())
        candidates.append({"method":name,"strength":val,"selected":selected})
    output = {"rank":rank,"starting_rank_approx_error_2_ha":float(np.sqrt(raw_sq)),
              "scans":candidates,"best_feasible_diagonal_trade":None}
    if best is not None:
        frac,name,val,k,err,a,b=best
        direct=residual.copy()
        direct[np.ix_(diag,~diag)]-=a.T@b
        direct[np.ix_(~diag,diag)]-=b.T@a
        direct[np.ix_(~diag,~diag)]-=b.T@b
        verified=float(np.linalg.norm(direct))
        if abs(verified-err)>5e-10: raise ArithmeticError("Direct error disagrees")
        output["best_feasible_diagonal_trade"]={"method":name,"strength":val,"channels":k,
                                               "fraction_diag_trace":frac,"direct_error_2_ha":verified}
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ranks",type=int,nargs="+",default=[320,384])
    a=p.parse_args()
    t,diag,_,_=pair_target()
    eig,v=eigh(t,subset_by_index=[len(t)-max(a.ranks),len(t)-1],check_finite=False)
    if eig[0]<=0: raise ValueError("Selected rank includes nonpositive modes")
    d={"scope":"FeMoCo two-body diagnostic only; not a valid R/B/C factor fit or verifier pass.",
       "interpretation":"Move selected orthogonal channels to pure-diagonal storage, delete only their offdiagonal components, leave all other rank-truncated channels unchanged. The retained PSD is scored against the fixed shifted target.",
       "results":[sweep(t,diag,v,eig,r) for r in a.ranks]}
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(d,f,indent=2,allow_nan=False);f.write("\n")
    for x in d["results"]:
        print(x["rank"],x["starting_rank_approx_error_2_ha"], x["best_feasible_diagonal_trade"],
              x["scans"][0]["selected"]["22"])


if __name__=="__main__":
    main()
