"""Original one-CPU-thread, fixed-shift FeMoCo factorization prescreen.

Minimize the official two-body Frobenius residual in orthonormal symmetric
orbital-pair coordinates. This is continuous shape fitting only; there are no
ANGLE_k circuits, and error_1, E_gap, Lambda, and scored cost have not passed.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from dfthcsos.scoreinfra.reference import check_fcidump, load_reference, load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower


class Pairs:
    """Orthonormal coordinates preserve the full-index Frobenius norm."""

    def __init__(self, n):
        self.n = n
        self.i, self.j = np.tril_indices(n)
        self.s = np.sqrt(np.where(self.i == self.j, 1.0, 2.0))

    def unfold(self, c):
        out = np.zeros((*c.shape[:-1], self.n, self.n), dtype=c.dtype)
        axis = c / self.s
        out[..., self.i, self.j] = axis
        out[..., self.j, self.i] = axis
        return out

    def projects(self, u):
        return u[..., self.i] * u[..., self.j] * self.s

    def operator(self, tei, shift):
        i, j, s = self.i, self.j, self.s
        H = tei[i[:, None], j[:, None], i[None, :], j[None, :]]
        H *= s[:, None] * s
        h = shift[i, j] * s
        diag = (i == j).astype(np.float64)
        H += (h[:, None] * diag + diag[:, None] * h) * 0.5
        if not np.all(np.isfinite(H)) or not np.allclose(H, H.T, rtol=0, atol=1e-12):
            raise ValueError("Invalid pair-space FeMoCo operator")
        return H


class Objective:
    def __init__(self, pairs, h, active=None):
        self.pairs = pairs
        self.h = h
        self.active = active
        self.h2 = np.sum(h*h) if h is not None else np.sum(active[0]**2)

    def vals(self, w, u, grad=True):
        """Return 1/4 squared residual (and exact analytic gradient if requested)."""
        R, B, N = u.shape
        C = w.shape[-1]
        norm = np.linalg.norm(u, axis=-1, keepdims=True)
        if np.any(norm <= 1e-14):
            raise ValueError("A basis row has zero norm.")
        u = u / norm
        p = self.pairs.projects(u)
        x = (w.swapaxes(-1,-2) @ p).reshape(R*C, -1)
        gram = x @ x.T
        if self.active is None:
            xa = x @ self.h
            align = np.sum(x * xa)
        else:
            eig, basis = self.active
            coeff = x @ basis
            weighted = coeff * eig
            align = np.sum(weighted * coeff)
            xa = weighted @ basis.T if grad else None
        value = (np.sum(gram*gram) - 2*align + self.h2) * 0.25
        if not grad:
            return value
        dx = (gram @ x - xa).reshape(R,C,-1)
        dw = p @ dx.swapaxes(-1,-2)
        dp = w @ dx
        du = 2 * np.einsum("...ij,...j->...i", self.pairs.unfold(dp), u)
        du = (du - np.sum(du * u, axis=-1, keepdims=True) * u) / norm
        return value, dw, du


def seed_from_eigenprojectors(pairs, e, v, r, b, c, seed):
    """Fit rank-one orbital projectors to same-group spectral fragments."""
    rng = np.random.default_rng(seed)
    # Assign equally sized blocks after ordering by decreasing eigenvalue.
    active = np.maximum(e[-r*c:][::-1], 0)
    spectra = v[:,-r*c:][:,::-1].T * np.sqrt(active)[:, None]
    spectra = spectra.reshape(r,c,-1)
    weights = np.empty((r,b,c))
    atoms = np.empty((r,b,pairs.n))
    for k in range(r):
        ev, q = np.linalg.eigh(pairs.unfold(spectra[k]))
        # Candidate rank-one projectors are real orbital eigenvectors of
        # each spectral fragment. For each rho, greedily add the projector
        # which most reduces residual over the entire fragment block.
        lib = q.swapaxes(1,2).reshape(-1,pairs.n)
        lib = np.vstack((lib, np.eye(pairs.n), rng.normal(size=(b,pairs.n))))
        lib /= np.linalg.norm(lib, axis=1, keepdims=True)
        dictionary = pairs.projects(lib)
        target = spectra[k]
        residual = target.copy()
        qsel = np.empty((b,dictionary.shape[1]))
        remaining = np.ones(len(lib), dtype=bool)
        selected = []
        # Maintain orthogonalized candidate norms to score improvement
        # after accounting for directions already in the derivative space.
        norm2 = np.ones(len(lib))
        match = target @ dictionary.T
        for col in range(b):
            benefit = np.sum(match*match, axis=0)/np.maximum(1e-15, norm2)
            benefit[~remaining | (norm2<1e-12)] = -np.inf
            sel = int(benefit.argmax())
            if not np.isfinite(benefit[sel]):
                raise RuntimeError("Projector library does not span requested B.")
            q = dictionary[sel].copy()
            if col:
                q -= (qsel[:col]@q) @ qsel[:col]
            q /= np.linalg.norm(q)
            qsel[col] = q
            projection = dictionary @ q
            coef = residual @ q
            norm2 -= projection*projection
            match -= coef[:,None]*projection
            residual -= coef[:,None]*q
            selected.append(sel)
            remaining[sel] = False
        p = dictionary[selected]
        weights[k] = np.linalg.lstsq(p.T, target.T, rcond=1e-12)[0]
        atoms[k] = lib[selected]
    return weights, atoms


def finite_differences():
    rg = np.random.default_rng(14)
    p = Pairs(6)
    sw, su = (2,4,3), (2,4,6)
    w, u = rg.normal(size=sw), rg.normal(size=su)
    f = rg.normal(size=(7,len(p.s)))
    h = f.T @ f
    obj = Objective(p,h)
    val,dw,du = obj.vals(w,u)
    e,v = eigh(h)
    spec = Objective(p,None,active=(e,v))
    sv,sw_,su_ = spec.vals(w,u)
    np.testing.assert_allclose(sv,val,rtol=0,atol=1e-9)
    np.testing.assert_allclose(sw_,dw,rtol=0,atol=1e-9)
    np.testing.assert_allclose(su_,du,rtol=0,atol=1e-9)
    for _ in range(10):
        wd, ud = rg.normal(size=sw), rg.normal(size=su)
        a = np.sum(wd*dw)+np.sum(ud*du)
        h = 2e-6
        b = (obj.vals(w+h*wd,u+h*ud,False)-obj.vals(w-h*wd,u-h*ud,False))/(2*h)
        np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-6)
    print("Synthetic directional finite differences and exact spectral gradient agree.",flush=True)


def fit(path, shape, steps, seed, rank, mode, initial):
    ref = load_reference(check_fcidump())
    p = Pairs(ref["orbitals"])
    fixed = load_fixed_shifts()
    H = p.operator(ref["tei"],symmetric_from_lower(fixed["Hsym_lower"],p.n))
    del ref
    r,b,c = shape
    k = max(r*c,rank)
    eig,v = eigh(H,subset_by_index=(len(H)-k,len(H)-1),driver="evr")
    rng = np.random.default_rng(seed)
    if initial is not None:
        z = np.load(initial,allow_pickle=False)
        w0,u0 = np.asarray(z["W"],dtype=np.float64),np.asarray(z["U"],dtype=np.float64)
        if (w0.shape,u0.shape) != ((r,b,c),(r,b,p.n)):
            raise ValueError("Input NPZ shape does not match --shape.")
    elif mode == "random":
        w0 = rng.normal(0,.01,size=(r,b,c))
        u0 = rng.normal(size=(r,b,p.n))
    else:
        w0,u0 = seed_from_eigenprojectors(p,eig,v,r,b,c,seed)
    u0 /= np.linalg.norm(u0,axis=-1,keepdims=True)
    obj = Objective(p,None,active=(eig[-rank:],v[:,-rank:]))
    ex = Objective(p,H)
    sizew = w0.size
    def unpack(x):
        return x[:sizew].reshape(w0.shape),x[sizew:].reshape(u0.shape)
    def func(x):
        value,dw,du = obj.vals(*unpack(x))
        return value,np.concatenate((dw.ravel(),du.ravel()))
    x0 = np.concatenate((w0.ravel(),u0.ravel()))
    start = time.perf_counter()
    def row(x,step):
        exact = 2*np.sqrt(max(ex.vals(*unpack(x),grad=False),0))
        proj = 2*np.sqrt(max(obj.vals(*unpack(x),grad=False),0))
        values = {"step":step,"exact_e2_mHa":float(exact*1000),
                  "projected_e2_mHa":float(proj*1000),
                  "seconds":time.perf_counter()-start}
        print(json.dumps(values),flush=True)
        return values
    logs = [row(x0,0)]
    iterations = 0
    def cb(x):
        nonlocal iterations
        iterations += 1
        if iterations in (1,5,10) or iterations%20 == 0:
            logs.append(row(x,iterations))
    res = minimize(func,x0,method="L-BFGS-B",jac=True,callback=cb,
                   options={"maxiter":steps,"maxls":45,"maxcor":10,"ftol":1e-16,"gtol":1e-13})
    if logs[-1]["step"] != iterations:
        logs.append(row(res.x,iterations))
    w,u = unpack(res.x)
    u /= np.linalg.norm(u,axis=-1,keepdims=True)
    np.savez_compressed(path.with_suffix(".npz"), U=u, W=w)
    report = {"scope":"Original continuous paired-index FeMoCo two-body E2 only. Not a scored candidate or full acceptance.",
              "RBC":shape,"seed":seed,"init":mode,"projected_rank":rank,
              "history":logs,"solver_status":str(res.message),"nfev":int(res.nfev),
              "official_integrals_sha256":hashlib.sha256(check_fcidump().read_bytes()).hexdigest()}
    path.write_text(json.dumps(report,indent=2)+"\n")
    print("Saved",path,flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--init",type=Path)
    parser.add_argument("--mode",choices=("eigenprojectors","random"),default="eigenprojectors")
    parser.add_argument("--shape",type=int,nargs=3,default=(12,48,28))
    parser.add_argument("--rank",type=int,default=352)
    parser.add_argument("--steps",type=int,default=120)
    parser.add_argument("--seed",type=int,default=16)
    args = parser.parse_args()
    if args.self_test:
        finite_differences()
    if args.out:
        fit(args.out,args.shape,args.steps,args.seed,args.rank,args.mode,args.init)
    elif not args.self_test:
        parser.error("--out or --self-test required")

if __name__ == "__main__":
    main()
