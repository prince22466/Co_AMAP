"""Variable projection of a real, target-only FeMoCo orbital dictionary.

Optimizes the weight-free projection onto the span of 18*63 rank-one features.
No inherited orbital rows or weights. Does not satisfy the grouped factor or
angle contracts; a relaxed full-target E2 check is only an early gate.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cholesky, eigh, qr, solve_triangular
from scipy.optimize import minimize


def atoms_and_unit(x, n, p, q, scale):
    x = x.reshape(-1, n)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.min(norms) < 1e-14:
        raise ValueError("zero-length orbitals")
    u = x/norms
    return u[:, p]*u[:, q]*scale, u, norms


def objective(factors, n, p, q, scale):
    """Residual to the span projector and derivative w.r.t. raw orbitals.

    P=Q^T Q from active rank-one feature rows A; Q=L^-1 A, L=chol(A A^T).
    With target T=F^T F the captured squared Frobenius norm is
    ||M^T M||_F^2, M=Q F^T. The variable-projected gradient w.r.t. A is
    -4 L^-T M (M^T M) (F-M^T Q); chain rule includes normalization of each row.
    """
    true_gram = factors @ factors.T
    def loss(x):
        a,u,norms = atoms_and_unit(x,n,p,q,scale)
        try:
            l = cholesky(a @ a.T, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return np.inf, np.zeros_like(x)
        ortho = solve_triangular(l,a,lower=True,check_finite=False)
        m = ortho @ factors.T
        gram = m.T @ m
        error_sq = np.einsum("ij,ij->", true_gram-gram,true_gram+gram)
        grad_a = solve_triangular(l.T, -4*(m @ gram) @ (factors - m.T @ ortho),
                                  lower=False,check_finite=False)
        gmat = np.empty((len(u),n,n))
        gmat[:,p,q] = gmat[:,q,p] = grad_a/scale
        gradient = 2*np.einsum("rij,rj->ri",gmat,u)
        gradient = (gradient - np.sum(gradient*u,axis=1,keepdims=True)*u)/norms
        return float(error_sq), gradient.ravel()
    return loss


def direct_projection_bound(target, x, n, p, q, scale):
    """Independent full-target QR, not the truncated Cholesky train objective."""
    a, _, _ = atoms_and_unit(x,n,p,q,scale)
    qb = qr(a.T,mode="economic",check_finite=False)[0]
    target_projected = qb @ (qb.T @ target @ qb) @ qb.T
    return float(np.linalg.norm(target-target_projected))


def gradient_check(loss,x,seed,directions=3):
    rng = np.random.default_rng(seed)
    obj, grad = loss(x)
    out = []
    for _ in range(directions):
        d = rng.normal(size=x.shape)
        d /= np.linalg.norm(d)
        delta = 2e-6
        finite = (loss(x+delta*d)[0]-loss(x-delta*d)[0])/(2*delta)
        analytic = float(d @ grad)
        out.append({"finite":finite,"analytic":analytic,"abs_difference":abs(finite-analytic)})
    if max(z["abs_difference"] for z in out)>2e-6:
        raise AssertionError(f"gradient check failed: {out}")
    return {"objective":obj,"checks":out}


def import_initializer(path):
    spec = importlib.util.spec_from_file_location("target_greedy", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier",type=Path,required=True,help="official dfthcsos directory")
    parser.add_argument("--input",type=Path,required=True,help="existing FeMoCo NPZ, reference handle only")
    parser.add_argument("--greedy-source",type=Path,required=True,help="prior round's target_greedy.py")
    parser.add_argument("--output",type=Path,required=True,help="output JSON file")
    parser.add_argument("--iterations",type=int,default=200)
    parser.add_argument("--keep-every",type=int,default=25)
    parser.add_argument("--warm-start", type=Path,
                        help="resume from this optimizer's scratch orbitals, never an inherited S21 array")
    parser.add_argument("--write-local-orbitals",type=Path,
                        help="optional scratch output only; not a submission")
    args = parser.parse_args()
    if args.iterations < 1 or args.keep_every < 1:
        parser.error("iterations and keep-every must be positive")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    initializer = import_initializer(args.greedy_source)
    sys.path.insert(0,str(args.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    data = load_inputs(args.input)
    n = data.num_orbitals
    if n != 76:
        raise ValueError(f"expected 76 FeMoCo orbitals, found {n}")
    p,q = np.tril_indices(n)
    scale = np.where(p==q,1.,np.sqrt(2.))
    target = data.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*scale[:,None]*scale[None,:]
    I,S = (p==q).astype(float),data.S[p,q]*scale
    target += .5*(np.outer(I,S)+np.outer(S,I))
    r,b,c = 18,63,23
    rank = r*c
    d,v = eigh(target,subset_by_index=(len(target)-rank,len(target)-1),
               check_finite=False,driver="evr")
    if min(d) <= 0:
        raise ValueError("retained orbital eigenvalues must be positive")
    factors = np.sqrt(d[::-1,None])*v[:,::-1].T
    tail = float(np.linalg.norm(target-factors.T@factors))
    if args.warm_start is not None:
        warm = np.load(args.warm_start,allow_pickle=False)
        if warm.shape != (r,b,n) or not np.all(np.isfinite(warm)):
            raise ValueError(f"invalid scratch orbital array (expected {(r,b,n)})")
        x = warm.ravel()
    else:
        generators = initializer.from_packed(factors,p,q,scale,n)
        groups = initializer.affinity_clusters(generators,p,q,scale,r,c)
        orbital_groups = [initializer.greedy_atoms(generators[g],b,p,q,scale)[0] for g in groups]
        x = np.concatenate(orbital_groups).ravel()
    loss = objective(factors,n,p,q,scale)
    check_n = 8
    pi,qi = np.tril_indices(check_n)
    sq = np.where(pi==qi,1.,np.sqrt(2.))
    rng = np.random.default_rng(42)
    small = objective(rng.normal(size=(11,len(pi))),check_n,pi,qi,sq)
    grad_check = gradient_check(small,rng.normal(size=check_n*17),seed=43)
    real_grad_check = gradient_check(loss,x,seed=420,directions=1)
    result = {"shape":[r,b,c],"optimizer":"analytical variable projection on all real orbitals, L-BFGS",
              "target_fit_rank":rank,"target_eig_truncation_error_ha":tail,
              "gradient_check_small":grad_check,"gradient_check_full_shape":real_grad_check,
              "warm_start":args.warm_start is not None,
              "trajectory":[],"threshold_ha":.02}
    started = time.monotonic()
    counter = 0
    best, xbest = np.inf, None
    def checkpoint(vec, step):
        nonlocal best, xbest
        e2 = direct_projection_bound(target,vec,n,p,q,scale)
        loss_sq, grad = loss(vec)
        relax = float(np.sqrt(max(0.,loss_sq)))
        if abs(e2-relax) > tail+1e-7:
            raise AssertionError("independent full-ERI projection too far from low-rank fit")
        row = {"iteration":step,"truncated_e2_ha":relax,"full_relaxed_e2_ha":e2,
               "gradient_l2":float(np.linalg.norm(grad)),"elapsed_seconds":time.monotonic()-started}
        result["trajectory"].append(row)
        if e2 < best:
            best, xbest = e2, vec.copy()
            if args.write_local_orbitals is not None:
                orbitals = atoms_and_unit(xbest,n,p,q,scale)[1]
                np.save(args.write_local_orbitals, orbitals.reshape(r,b,n))
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        print(row,flush=True)
    checkpoint(x,0)
    def callback(vec):
        nonlocal counter
        counter += 1
        if counter in (5,10) or counter%args.keep_every == 0:
            checkpoint(vec,counter)
    end = minimize(loss,x,method="L-BFGS-B",jac=True,callback=callback,
                   options={"maxiter":args.iterations,"maxcor":12,"ftol":1e-14,
                            "gtol":1e-10,"maxls":25})
    if result["trajectory"][-1]["iteration"]!=end.nit:
        checkpoint(end.x,end.nit)
    result["best_full_relaxed_e2_ha"] = best
    result["solver"] = {"status":int(end.status),"message":str(end.message),
                        "iterations":int(end.nit),"evaluations":int(end.nfev)}
    args.output.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
