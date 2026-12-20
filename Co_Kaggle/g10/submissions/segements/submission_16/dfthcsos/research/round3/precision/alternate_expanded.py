"""Alternate exact FeMoCo lattice improvements and native-offset-preserving refit.

Given a certified finer archive, decode *its angle words* instead of the
possibly stale unrounded U array. All state and accepted steps are evaluated
against the fixed shipped shifted tensor; candidate export needs all official
word-level numerical gates, and still needs independent circuit verification.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from angle_screen import Problem, encode, huffman
from compact_refine import State
from dfthcsos.verify import evaluate_words, passes_accuracy


def report(**info):
    print(json.dumps(info, allow_nan=False), flush=True)


def initialize(fine, source_bits, bits, rng=None):
    """Nearest lower-bit words; optional seeded signs only at exact ties."""
    if not 3 <= bits < source_bits <= 20:
        raise ValueError("Require 3 <= target bits < source bits <= 20")
    scale = 1 << (source_bits - bits)
    lo, rem = fine // scale, fine % scale
    if rng is None:
        up = (lo & 1) != 0
    else:
        up = rng.integers(0, 2, size=fine.shape).astype(bool)
    return ((lo + ((2 * rem > scale) | ((2 * rem == scale) & up))) % (1 << bits))


def search_words(prob, edges, words, bits, steps, phase, limit=.01955):
    """Exact batched residual scheduler with a conservative Hessian screen."""
    step = np.pi / (1 << (bits - 1))
    state = State(prob, edges, words.copy(), bits)
    report(phase=phase, update=0, e2=float(np.sqrt(state.cost2)))
    for i in range(steps):
        if state.cost2 <= limit**2:
            break
        grad, diag = state.grad()
        # The screening model is only used to rank candidate moves. At
        # stalls, reduce conservatism (never relax exact acceptance).
        chosen = None
        for curvature_multiplier in (1., .50):
            gain = np.abs(grad)*step-curvature_multiplier*diag*step**2
            col = np.argmax(gain, axis=1)
            g = gain[np.arange(len(col)), col]
            ranked = np.argsort(-g, kind="stable")
            limit_rows = int(np.count_nonzero(g > 0))
            last_n = 0
            for batch in (160,96,48,24,12,6,3,1):
                n = min(batch, limit_rows)
                if n == 0:
                    break
                if n == last_n:
                    continue
                last_n = n
                r = ranked[:n]; c = col[r]
                sign = np.where(grad[r,c]<0, 1, -1)
                delta, trial = state.trial(r, c, sign)
                if delta < -1e-14:
                    state.apply(trial, delta)
                    chosen=(n,curvature_multiplier)
                    break
            if chosen:
                break
        if chosen is None:
            report(phase=phase, update=i+1, status="stalled", e2=float(np.sqrt(state.cost2)))
            break
        if i % 10 == 9 or i+1 == steps or state.cost2 <= limit**2:
            report(phase=phase,update=i+1,moved=chosen[0],curvature_multiplier=chosen[1],
                   e2=float(np.sqrt(state.cost2)))
    fresh = prob.packed_error(prob.packed_x(prob.vectors(state.words,edges,bits)))
    discrepancy = np.max(np.abs(fresh-state.r))
    if discrepancy>7e-10 or abs(np.linalg.norm(fresh)**2-state.cost2)>1e-9:
        raise ArithmeticError(f"Exact residual lost: {discrepancy}")
    return state.words, float(np.linalg.norm(fresh))


class ToleranceReached(Exception):
    pass


def coefficient_polish(p, edges, words, bits, steps, phase, limit=.01955, freeze=False):
    """Exact Gram least-squares with fixed native-offset contraction."""
    u=p.vectors(words, edges, bits)
    F=(p.scale*u[:,p.a]*u[:,p.b]).reshape(p.w.shape[:2]+(-1,))
    native=p.inputs.W
    rot=np.stack([np.linalg.qr(row[:,None],mode="complete")[0] for row in native])
    oriented=p.w@rot
    R,B,C=p.w.shape
    start=int(freeze)
    dim=C-start
    x0=oriented[:,:,start:].copy()
    # Optional fixed native offset axis; full physical coefficients remain
    # allowed. The scoring implementation reevaluates H1 spectra on export.
    if freeze:
        z0=(oriented[:,:,:1].transpose(0,2,1)@F)[:,0]
        const=z0.T@z0-p.target
    else:
        const=-p.target
    gram=F@F.transpose(0,2,1)
    # A tiny whitening ridge allows coincident rows after rounding. We
    # always use original physical F in objective and final verifier.
    ch=np.linalg.cholesky(gram+1e-10*np.eye(B)[None,:,:])
    orth=np.stack([solve_triangular(l,f,lower=True,check_finite=False) for l,f in zip(ch,F,strict=True)])
    old=(ch.transpose(0,2,1)@x0).ravel()
    phases=[];best=[float("inf"),None]
    calls=0
    def objective(y):
        nonlocal calls
        calls+=1
        var=y.reshape(R,B,dim)
        z=(var.transpose(0,2,1)@orth).reshape(R*dim,-1)
        res=const+z.T@z
        norm2=float(np.sum(res*res))
        if norm2 < best[0]:
            best[:]=[norm2,y.copy()]
            phases.append(norm2)
            if calls == 1 or len(phases)%5==0 or norm2 < limit**2:
                report(phase=phase,eval=calls,e2=float(np.sqrt(norm2)))
            if norm2 < limit**2:
                raise ToleranceReached
        g=(4.*z@res).reshape(R,dim,-1)
        grad=(orth@g.transpose(0,2,1)).ravel()
        d=y-old
        anchor=2e-6
        return (norm2+anchor*(d@d))*1e4,(grad+2.*anchor*d)*1e4
    try:
        fit=minimize(objective,old,jac=True,method="L-BFGS-B",
                    options=dict(maxiter=steps,ftol=1e-12,gtol=1e-8,maxcor=10))
        status=str(fit.message)
    except ToleranceReached:
        status="training_margin_reached"
    if best[1] is None: raise ArithmeticError("No exact residual")
    oriented[:,:,start:]=np.stack([solve_triangular(l.T,v,lower=False,check_finite=False)
                               for l,v in zip(ch,best[1].reshape(R,B,dim),strict=True)])
    new=oriented@rot.transpose(0,2,1)
    err=np.max(np.abs(np.einsum("rc,rbc->rb",native,new-p.w)))
    if freeze and err>6e-10: raise ArithmeticError(f"Native offset moved {err}")
    before=float(np.sqrt(phases[0])); after=float(np.sqrt(best[0]))
    p.w=new
    p.inputs=replace(p.inputs,w=new)
    report(phase=phase,eval=calls,status=status,e2_before=before,e2=after,max_offset_contraction_error=float(err))
    return after


def numeric(p, edges, words, bits):
    x=p.packed_x(p.vectors(words,edges,bits))
    one=encode(p.spectral_one(x),edges,bits,short=True)
    words=np.concatenate((one,words),axis=0)
    return evaluate_words(p.inputs,words,edges,bits),words


def scientific_result(p, edges, bits, words, where, source, source_sha, use_stage):
    metrics, allwords=numeric(p,edges,words,bits)
    passed=bool(passes_accuracy(metrics))
    data=p.data|dict(U=p.vectors(words,edges,bits).reshape(p.w.shape[:2]+(p.n,)),
                     W=p.w,H2_I=p.inputs.W+p.w.sum(axis=1),
                     angle_words=allwords,tree_edges=edges)
    dest=where/f"b{bits}-{use_stage}-{'PASS' if passed else 'diagnostic'}.npz"
    with dest.open("xb") as h:
        np.savez_compressed(h,**data)
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    receipt=dict(stage=use_stage,bits=bits,shape=list(p.w.shape),passed_word_gates=passed,
                 verified_circuit=False, source=source.name,source_sha256=source_sha,
                 candidate=dest.name,candidate_sha256=digest,metrics=metrics)
    (where/f"b{bits}-{use_stage}.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    report(**receipt)
    return passed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source-bits",type=int,required=True)
    parser.add_argument("--bits",type=int,default=10)
    parser.add_argument("--tree",choices=("keep","weighted"),default="keep")
    parser.add_argument("--tie-seed",type=int)
    parser.add_argument("--cycles",type=int,default=100)
    parser.add_argument("--refit-steps",type=int,default=22)
    parser.add_argument("--alternations",type=int,default=3)
    parser.add_argument("--coefficient-first",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    p=Problem(args.source)
    # The fine source's current angular geometry is the only initialization
    # truth, especially after R changes and off-axis refinements.
    fine=p.data["angle_words"][p.n:]
    edges=p.data["tree_edges"]
    digest=hashlib.sha256(args.source.read_bytes()).hexdigest()
    require=np.max(fine)<(1<<args.source_bits) and np.min(fine)>=0
    if not require: raise ValueError("Source words outside declared precision")
    if args.source_bits==args.bits and args.tree=="keep":
        words=fine.copy()
    elif args.tree=="weighted":
        u=p.vectors(fine,edges,args.source_bits)
        edges=huffman(u,np.sum(p.w**2,axis=-1).ravel())
        words=encode(u,edges,args.bits,short=True)
    else:
        rng=None if args.tie_seed is None else np.random.default_rng(args.tie_seed)
        words=initialize(fine,args.source_bits,args.bits,rng)
    source_metrics=evaluate_words(p.inputs,p.data["angle_words"],p.data["tree_edges"],args.source_bits)
    report(phase="source",source_sha256=digest,metrics=source_metrics,shape=list(p.w.shape))
    trial,_=numeric(p,edges,words,args.bits)
    report(phase="rounded",metrics=trial,bits=args.bits,tree=args.tree,tie_seed=args.tie_seed)
    if args.coefficient_first:
        coefficient_polish(p,edges,words,args.bits,args.refit_steps,"coeff-initial",freeze=False)
    for sweep in range(args.alternations):
        words,e2=search_words(p,edges,words,args.bits,args.cycles,f"word-{sweep+1}")
        coefficient_polish(p,edges,words,args.bits,args.refit_steps,f"coeff-{sweep+1}",freeze=False)
        if scientific_result(p,edges,args.bits,words,args.out,args.source,digest,f"alt-{sweep+1}"):
            break


if __name__=="__main__":
    main()
