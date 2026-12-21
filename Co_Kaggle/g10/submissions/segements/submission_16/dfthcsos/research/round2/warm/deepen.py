"""Refine a genuine merged FeMoCo group; optionally emit a validated changed-R artifact."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import load_reference, check_fcidump
from merge_probe import N,I,J,D,feature,unpack,optimize,gap_term


def angles(vector, edges, bits):
    v = vector.copy()
    theta = np.empty((len(v), len(edges)))
    for k in range(len(edges)-1,-1,-1):
        p,q = edges[k]
        theta[:,k] = np.arctan2(v[:,q], v[:,p])
        v[:,p] = np.hypot(v[:,p], v[:,q])
        v[:,q] = 0.0
    return np.rint(theta/np.pi * 2**(bits-1)).astype(np.int64) % 2**bits


def polish_fixed_weights(u, w, old, target, offset, steps=50, gap_context=None):
    f = feature(u)
    g = f @ f.T
    t = f @ target @ f.T
    cross = f @ old.T
    t += cross @ cross.T
    col = w.shape[1]

    def optimize(y):
        y = y.reshape(-1,col)
        overlap = y.T @ g @ y
        val = float(np.sum(overlap**2)-2.*np.sum(y*(t@y)))
        if gap_context is not None:
            gp,dgp=gap_term(y.T @ f,offset,gap_context)
            val += gp
        else:
            dgp = np.zeros((col,len(I)))
        grad = 4.*(g @ y @ overlap - t @ y) + f@dgp.T
        return val*1e4, grad.ravel()*1e4

    fit = minimize(optimize, w.ravel(), jac=True, method="L-BFGS-B",
                    options={"maxiter":steps,"ftol":1e-10,"gtol":1e-7,"maxcor":12})
    return fit.x.reshape(w.shape),fit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--warm",type=Path,required=True)
    p.add_argument("--setup",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--bits",type=int,default=12)
    p.add_argument("--shift-weight",type=float,default=.003)
    p.add_argument("--sos-gap-target",type=float,help="Research penalty, exact word-level gate still checked")
    p.add_argument("--gap-weight",type=float,default=.012)
    p.add_argument("--save-diagnostic",action="store_true",help="Save an explicitly non-passing factorization for further research")
    a=p.parse_args()
    base=np.load(a.source,allow_pickle=False)
    packed=np.load(a.setup,allow_pickle=False)
    warm=np.load(a.warm,allow_pickle=False)
    new_u,new_w,offset=tuple(warm[k] for k in ("u","w","offset"))
    ix=warm["old_pair"]
    degrees=new_w.shape[1]
    w=packed["w"]; native=packed["wb"]-w.sum(axis=1); f=packed["f"]
    u=packed["u"][N:].reshape(w.shape[0],w.shape[1],N)
    z=np.einsum("rbc,rbp->rcp",w,f)
    full=z.reshape(-1,len(I))
    m=packed["m"]
    correction=m-full.T @ full
    old=z[ix].reshape(-1,len(I))
    oldoff=native[ix].ravel()
    Q=np.linalg.qr(oldoff[:, None],mode="complete")[0]
    V,_,_=np.linalg.svd(Q[:,1:].T @ old,full_matrices=False)
    P=np.column_stack((Q[:,0],Q[:,1:] @ V[:,:degrees-1]))
    assert np.linalg.norm(oldoff@P-offset)<1e-12
    gap_context = None
    if a.sos_gap_target is not None:
        if a.sos_gap_target < 3.94:
            p.error("Preserve a physical margin from the strict 3.914898-Ha gate")
        rest=np.einsum("rc,rcp->p",native,z) - oldoff@old
        s=packed["S"]; one=packed["one"]; beta=float(packed["beta"])
        h1_other=one-.5*113*s+beta*np.eye(N)-unpack(rest)
        constant=-22140.27335-float(packed["ecore"])+113*beta+.5*np.sum(native*native)
        gap_context=(h1_other,constant,a.sos_gap_target,a.gap_weight)
    first,last,offset,fit=optimize(new_u,new_w,old,oldoff,P,correction,a.steps,a.shift_weight,
                                  gap_context=gap_context)
    err0=float(np.linalg.norm(correction+old.T@old-first[2].T@first[2]))
    err1=float(np.linalg.norm(correction+old.T@old-last[2].T@last[2]))
    print(json.dumps({"pair":ix.tolist(),"start":err0,"continuous":err1,"shift_difference":last[4],
                      "nit":int(fit.nit),"status":str(fit.message)}),flush=True)
    e=base["tree_edges"]
    q=angles(last[0],e,a.bits)
    qp=reconstruct_u_vectors(q/2**(a.bits-1),e)
    afterw, fitw=polish_fixed_weights(qp,last[1],old,correction,offset,60,gap_context=gap_context)
    rebuilt=afterw.T@feature(qp)
    error=float(np.linalg.norm(correction+old.T@old-rebuilt.T@rebuilt))
    result=dict(error_2_quantized=error,steps_quantized=int(fitw.nit),pair=ix.tolist())
    print(json.dumps(result),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/"continuous_warm.npz",u=last[0],w=last[1],offset=offset,
                        old_pair=np.array(ix),brot=a.bits)
    np.savez_compressed(a.out/"quantized_warm.npz",u=qp,w=afterw,offset=offset,
                        old_pair=np.array(ix),brot=a.bits)
    if error > .02 and not a.save_diagnostic:
        return
    keep=np.ones(len(w),dtype=bool)
    keep[ix]=False
    if w.shape[2]<degrees:
        raise ValueError("This emitter assumes merged C does not exceed original C")
    new_wa=np.zeros_like(w[0]); new_wa[:,:degrees]=afterw
    new_oa=np.zeros_like(native[0]);new_oa[:degrees]=offset
    wout=np.concatenate((w[keep],new_wa[None]))
    oout=np.concatenate((native[keep],new_oa[None]))
    uout=np.concatenate((u[keep],qp[None]))
    s=packed["S"]; one=packed["one"]; beta=float(packed["beta"])
    # The original fixed symmetry shift is not optimized. Recompute the exact
    # eigenbasis of the legitimate new one-body term and quantize on same tree.
    ctr=np.einsum("rc,rbc->rb",oout,wout)
    h12=np.einsum("rb,rbp->p",ctr,feature(uout.reshape(-1,N)).reshape(*ctr.shape,-1))
    h1=one-.5*113*s+beta*np.eye(N)-unpack(h12)
    _, vectors=np.linalg.eigh(h1)
    w1=angles(vectors.T,e,a.bits)
    original=base["angle_words"][N:].reshape(w.shape[0],w.shape[1],N-1)
    w2=np.concatenate((original[keep],q[None]))
    allwords=np.concatenate((w1,w2.reshape(-1,N-1)))
    ref=load_reference(check_fcidump())
    metrics=evaluate_dfthc_angle_words(allwords,wout,oout,s,beta,ref,
                brot=a.bits,tree_edges=e,energy_upper=-22140.27335)
    result["metrics"]=metrics
    result["shape"]=list(wout.shape)
    result["passes_word_gates"]=bool(metrics["error_1"]<=.02 and metrics["error_2"]<=.02
        and metrics["Lambda"]>49.0 and metrics["E_gap"]>3.914898 and metrics["gap_in_domain"])
    costs=SpinFreeData_V1(*wout.shape,N,10,a.bits)
    result["mandatory_t"]=costs.outer_state_prep()+costs.inner_state_prep()+costs.givens_rotations()
    result["resource_scope"]="word-level; modified ANGLE circuits not yet built"
    (a.out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)
    if result["passes_word_gates"] or a.save_diagnostic:
        label="submission.npz" if result["passes_word_gates"] else "not_submission_diagnostic.npz"
        np.savez_compressed(a.out/label,angle_words=allwords,tree_edges=e,
            U=uout,W=wout,H2_I=oout+wout.sum(axis=1),H1_I=base["H1_I"],Hsym_lower=base["Hsym_lower"])

if __name__=="__main__":
    main()
