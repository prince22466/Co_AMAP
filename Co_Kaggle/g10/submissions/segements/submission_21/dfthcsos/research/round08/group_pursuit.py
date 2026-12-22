"""Learn a FeMoCo group dictionary by pursuing the current *tensor residual*.

Each group commits a positive semidefinite contribution of rank <=23 before
the next is selected. This is a real-angle two-body diagnostic only.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, eigh, qr, solve_triangular
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh


def span(u, p, q, scale):
    u = u.reshape(-1, int(max(p)) + 1)
    norms = np.linalg.norm(u, axis=1, keepdims=True)
    u = u / norms
    atoms = (u[:, p] * u[:, q]) * scale
    l = cholesky(atoms @ atoms.T, lower=True, check_finite=False)
    return u, norms, l, solve_triangular(l, atoms, lower=True, check_finite=False)


def fit_group(raw, target, p, q, scale, c, mode):
    u, norms, l, rows = span(raw, p, q, scale)
    rt = rows @ target
    d, v = eigh(rt @ rows.T, check_finite=False)
    d, v = np.maximum(0., d[-c:]), v[:, -c:]
    gram = (v * d) @ v.T
    capture = float(d @ d)
    if mode == "cost":
        return -capture
    if mode == "factor":
        return capture, (v * np.sqrt(d)).T @ rows, u
    grad = solve_triangular(
        l.T, -4 * gram @ (rt - (rt @ rows.T) @ rows),
        lower=False, check_finite=False)
    mat = np.empty((len(u), u.shape[1], u.shape[1]))
    mat[:, p, q] = mat[:, q, p] = grad / scale
    du = 2 * np.einsum("aij,aj->ai", mat, u)
    du = (du - np.sum(du * u, axis=1, keepdims=True) * u) / norms
    return -capture, du.ravel()


def make_starts(directions, p, q, scale, b):
    # Candidate frames from one/two/four unrelated modes, with no inherited
    # S21 orbitals or covariance clustering. Multiple modes need not commute.
    mats = np.empty((len(directions), max(p)+1, max(p)+1))
    mats[:, p, q] = mats[:, q, p] = directions / scale
    vals, vecs = np.linalg.eigh(mats)
    out = []
    for k in (1, 2, 4):
        blocks = []
        for j in range(k):
            count = b // k + int(j < (b % k))
            ids = np.argsort(-abs(vals[j]), kind="stable")[:count]
            blocks.append(vecs[j][:, ids].T)
        out.append(np.concatenate(blocks))
    return out


def coeff_polish(target, orbitals, p, q, scale, c, sweeps):
    r,b,_ = orbitals.shape
    frames = np.stack([span(group, p, q, scale)[3] for group in orbitals])
    flat = frames.reshape(r*b, -1)
    cross = (flat @ flat.T).reshape(r,b,r,b).transpose(0,2,1,3)
    residual = (frames @ target) @ frames.transpose(0,2,1)
    local = np.zeros((r,b,b))
    factors = np.zeros((r,c,b))
    trace = []
    for sn in range(sweeps):
        for i in range(r):
            d,v = eigh(residual[i],check_finite=False)
            d,v = np.maximum(0., d[-c:]),v[:, -c:]
            factors[i] = (v * np.sqrt(d)).T
            new = (v * d) @ v.T
            delta = new-local[i]
            local[i] = new
            for j in range(r):
                if i != j:
                    residual[j] -= cross[j,i] @ delta @ cross[j,i].T
        if sn+1 in (1,5,10,sweeps):
            f = (factors @ frames).reshape(r*c,-1)
            trace.append({"sweeps":sn+1, "full_grouped_psd_e2_ha":float(np.linalg.norm(target-f.T@f))})
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=["static","pursuit"],default="pursuit")
    parser.add_argument("--local-steps",type=int,default=5)
    parser.add_argument("--sweeps",type=int,default=20)
    parser.add_argument("--local-orbitals",type=Path)
    args = parser.parse_args()
    if args.local_steps < 0 or args.sweeps < 0:
        parser.error("step counts must be nonnegative")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    data = load_inputs(args.input)
    n = data.num_orbitals
    assert n == 76
    p,q = np.tril_indices(n)
    scale = np.where(p==q,1.,np.sqrt(2.))
    target = data.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*scale[:,None]*scale[None,:]
    I,S = (p==q).astype(float),data.S[p,q]*scale
    target += .5*(np.outer(I,S)+np.outer(S,I))
    r,b,c=18,63,23
    rng = np.random.default_rng(20261222)
    if args.mode=="static":
        _, fixed = eigh(target, subset_by_index=(len(target)-r*c,len(target)-1),
                        driver="evr", check_finite=False)
        fixed = fixed[:,::-1]
    result = {"shape":[r,b,c],"mode":args.mode,"local_steps":args.local_steps,
              "threshold_ha":.02,"negative_channels":0,"trace":[]}
    remaining=target.copy()
    orbitals,factor_rows=[],[]
    for i in range(r):
        if args.mode=="static":
            dirs = fixed[:,i*c:i*c+4].T
        else:
            d,v=eigsh(remaining,k=4,which="LA",v0=rng.normal(size=len(remaining)),tol=1e-10)
            dirs = v[:,np.argsort(-d)].T
        starts=make_starts(dirs,p,q,scale,b)
        loss=lambda x:fit_group(x,remaining,p,q,scale,c,"gradient")
        costs = [fit_group(x,remaining,p,q,scale,c,"cost") for x in starts]
        k=int(np.argmin(costs))
        x=starts[k].ravel()
        if i==0:
            s=rng.normal(size=len(x));s /= np.linalg.norm(s)
            h=5e-6
            fd=(loss(x+h*s)[0]-loss(x-h*s)[0])/(2*h)
            ad=s@loss(x)[1]
            result["gradient_abs_error"]=float(abs(fd-ad))
            if abs(fd-ad)>2e-6:
                raise RuntimeError(f"gradient mismatch: {fd} vs {ad}")
        if args.local_steps:
            opt=minimize(loss,x,method="L-BFGS-B",jac=True,
                         options={"maxiter":args.local_steps,"maxcor":7,"ftol":1e-14})
            x=opt.x
        capture,z,u=fit_group(x,remaining,p,q,scale,c,"factor")
        before=float(np.sum(remaining**2))
        remaining -= z.T@z
        e2=float(np.linalg.norm(remaining))
        if abs(before-e2**2-capture)>1e-6:
            raise RuntimeError("projection/direct decrement disagree")
        orbitals.append(u);factor_rows.append(z)
        result["trace"].append({"groups":i+1,"selected_num_seed_modes":(1,2,4)[k],
                                  "captured_squared_ha":capture,"true_grouped_e2_ha":e2})
        print(i+1, round(e2,6),flush=True)
    u=np.stack(orbitals)
    f=np.concatenate(factor_rows)
    result["direct_achieved_psd_grouped_e2_ha"]=float(np.linalg.norm(target-f.T@f))
    rows=u.reshape(-1,n)
    atoms=rows[:,p]*rows[:,q]*scale
    Q=qr(atoms.T,mode="economic",check_finite=False)[0]
    result["unrestricted_global_projection_lower_bound_ha"]=float(
        np.linalg.norm(target-Q@(Q.T@target@Q)@Q.T))
    if args.sweeps:
        result["fixed_dictionary_psd_rank23_polish"]=coeff_polish(target,u,p,q,scale,c,args.sweeps)
    if args.local_orbitals is not None:
        np.save(args.local_orbitals,u)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k!="trace"},flush=True)


if __name__=="__main__":
    main()
