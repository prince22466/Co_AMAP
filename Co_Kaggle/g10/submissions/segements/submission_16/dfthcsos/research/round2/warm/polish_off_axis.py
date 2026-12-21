"""Globally refit FeMoCo coefficients at a fixed quantized orbital geometry.

Optimize all coefficients perpendicular to each group's native SOS offset.
The actual fixed FeMoCo target (not the previous factorization) supplies the
Gram residual. Orthogonal coordinates keep the one-body correction and
native-offset norm unchanged; new coefficients may use the full retained
basis-of-orbital-projectors span, unlike a covariance-only channel refit.
"""
from __future__ import annotations

import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words,reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import check_fcidump,load_reference
from merge_probe import N,feature


class ReachedTolerance(Exception):
    pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("packed",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--brot",type=int,default=11)
    parser.add_argument("--steps",type=int,default=26)
    parser.add_argument("--e2-target",type=float,default=.01955)
    args=parser.parse_args()
    source=np.load(args.source,allow_pickle=False)
    d=np.load(args.packed,allow_pickle=False)
    w=source["W"].astype(np.float64); wb=source["H2_I"].astype(np.float64)
    native=wb-w.sum(axis=1)
    r,b,c=w.shape
    words=source["angle_words"]; edges=source["tree_edges"]
    u=reconstruct_u_vectors(words/2**(args.brot-1),edges)
    P=feature(u[N:]).reshape(r,b,-1)
    # Whiten each physical projector span. Keep the explicit original f in
    # final verification to avoid relying on numerical cancellation.
    L=np.linalg.cholesky(P@P.transpose(0,2,1))
    orth=np.stack([solve_triangular(l,p,lower=True,check_finite=False) for l,p in zip(L,P,strict=True)])
    q=np.stack([np.linalg.qr(row[:,None],mode="complete")[0] for row in native])
    oriented=w@q
    a=L.transpose(0,2,1)@oriented
    z0=(a[:,:,:1].transpose(0,2,1)@orth)[:,0]
    constant=z0.T@z0-d["m"]
    base=a[:,:,1:].copy()
    old=base.ravel().copy()
    history=[]; latest=[]
    tol=args.e2_target
    anchor=1e-5

    def objective(x):
        cvar=x.reshape(r,b,c-1)
        z=(cvar.transpose(0,2,1)@orth).reshape(r*(c-1),-1)
        residual=constant+z.T@z
        norm2=float(np.sum(residual**2))
        norm=np.sqrt(norm2)
        err=float(norm)
        if not history or err < min(history):
            history.append(err)
            print(json.dumps({"physical_e2":err,"elapsed_eval":len(latest)+1}),flush=True)
            latest[:] = [x.copy(),err,len(history)]
            if err < tol:
                raise ReachedTolerance
        g=(4.*z@residual).reshape(r,c-1,-1)
        grad=(orth@g.transpose(0,2,1)).ravel()
        y=x-old
        loss=norm2+anchor*(y@y)
        return loss*1e4,(grad+2.*anchor*y)*1e4

    try:
        fit=minimize(objective,old,jac=True,method="L-BFGS-B",
                    options={"maxiter":args.steps,"ftol":1e-11,"gtol":1e-8,"maxcor":10})
        status=str(fit.message)
    except ReachedTolerance:
        status="physical error target achieved"
    if not latest:
        raise RuntimeError("No fit progress observed")
    x,fiterror,steps=latest
    a[:,:,1:]=x.reshape(r,b,c-1)
    neworiented=np.stack([solve_triangular(l.T,aw,lower=False,check_finite=False)
                       for l,aw in zip(L,a,strict=True)])
    W=neworiented@q.transpose(0,2,1)
    before=np.einsum("rc,rbc->rb",native,w)
    after=np.einsum("rc,rbc->rb",native,W)
    if np.max(np.abs(before-after))>5e-10:
        raise ArithmeticError("Native offset contraction changed during off-axis refit")
    ref=load_reference(check_fcidump())
    metrics=evaluate_dfthc_angle_words(words,W,native,d["S"],float(d["beta"]),ref,
            brot=args.brot,tree_edges=edges,energy_upper=-22140.27335)
    passes=bool(metrics["error_1"]<=.02 and metrics["error_2"]<=.02 and metrics["Lambda"]>49.
                and metrics["E_gap"]>3.914898 and metrics["gap_in_domain"])
    print(json.dumps({"passes_word_gates":passes,"best_error_evaluations":steps,
        "error0":history[0],"last_fit_error":fiterror,"status":status,"metrics":metrics}),flush=True)
    if passes:
        with args.output.open("xb") as file:
            np.savez_compressed(file,W=W,H2_I=native+W.sum(axis=1),
                **{k:source[k] for k in ("angle_words","U","tree_edges","H1_I","Hsym_lower")})
if __name__=="__main__":
    main()
