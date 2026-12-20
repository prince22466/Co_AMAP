"""Matrix-free Veronese/Gram Gauss–Newton diagnostic for fixed FeMoCo only.

This is a local continuous refit and a separate actual-word lattice check.
It does not build circuits or certify a valid submission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


def normalize(u):
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


class PairBasis:
    """Isometry on symmetric matrices with Frobenius inner product."""

    def __init__(self, n):
        self.n = n
        self.i, self.j = np.tril_indices(n)
        self.d = np.where(self.i == self.j, 1., np.sqrt(2.))

    def feature(self, u):
        return u[..., self.i] * u[..., self.j] * self.d

    def feature_jvp(self, u, v):
        return (u[..., self.i] * v[..., self.j] + v[..., self.i] * u[..., self.j]) * self.d

    def matrix(self, y):
        out = np.zeros((*y.shape[:-1], self.n, self.n))
        out[..., self.i, self.j] = y / self.d
        out[..., self.j, self.i] = y / self.d
        return out

    def feature_vjp(self, u, y):
        return 2. * (self.matrix(y) @ u[..., None])[..., 0]


def tangent(u, v):
    return v - (u * v).sum(axis=-1, keepdims=True) * u


class LocalModel:
    """One local chart around unit orbitals and coefficient blocks."""

    def __init__(self, pair, u, w, mode):
        self.pair, self.u, self.w = pair, u, w
        self.mode = mode
        self.f = pair.feature(u)
        self.x3 = w.swapaxes(1, 2) @ self.f
        self.r, self.c, self.p = self.x3.shape
        self.x = self.x3.reshape(-1, self.p)
        self.xx = self.x @ self.x.T
        self.uscale = 1. / np.maximum(.25, np.linalg.norm(w, axis=2, keepdims=True))
        # Whiten the coefficient tangent chart without changing X. Weak
        # singular directions are excluded instead of boosting their W norm.
        left, singular, self.q = np.linalg.svd(self.f, full_matrices=False)
        self.good = singular > singular[:, :1] * 1.e-6
        inv = np.divide(1., singular, out=np.zeros_like(singular), where=self.good)
        self.wp = left * inv[:, None, :]
        self.q[~self.good] = 0.
        self.size = u.size + w.size

    def split(self, z):
        dv = z[:self.u.size].reshape(self.u.shape)
        dp = z[self.u.size:].reshape(self.w.shape)
        return dv, dp

    def physical_delta(self, z):
        dv, dp = self.split(z)
        du = tangent(self.u, dv) * self.uscale if self.mode != "weights" else np.zeros_like(dv)
        dw = self.wp @ dp if self.mode != "orbitals" else np.zeros_like(dp)
        return du, dw

    def xjvp(self, z):
        dv, dp = self.split(z)
        y = np.zeros_like(self.x3)
        if self.mode != "weights":
            df = self.pair.feature_jvp(self.u, tangent(self.u, dv) * self.uscale)
            y += self.w.swapaxes(1, 2) @ df
        if self.mode != "orbitals":
            y += dp.swapaxes(1, 2) @ self.q
        return y.reshape(self.x.shape)

    def xvjp(self, y):
        y = y.reshape(self.x3.shape)
        dv, dp = np.zeros_like(self.u), np.zeros_like(self.w)
        if self.mode != "weights":
            dv = tangent(self.u, self.pair.feature_vjp(self.u, self.w @ y)) * self.uscale
        if self.mode != "orbitals":
            dp = self.q @ y.swapaxes(1, 2)
        return np.r_[dv.ravel(), dp.ravel()]

    def xh(self, dx):
        return self.x.T @ dx + dx.T @ self.x

    def normal(self, z):
        dx = self.xjvp(z)
        return self.xvjp(2. * (self.xx @ dx + (self.x @ dx.T) @ self.x))

    def linear_error_sq(self, z, base_sq, xerr):
        dx = self.xjvp(z)
        cross = self.x @ dx.T
        # The two terms are tr((X X^T)(dX dX^T)) and tr(cross²).
        quad = 2.*(np.sum(self.xx * (dx@dx.T)) + np.sum(cross * cross.T))
        return max(0., float(base_sq + 4.*np.sum(xerr*dx) + quad))


def target_fe():
    from dfthcsos.scoreinfra.reference import check_fcidump, load_fixed_shifts, load_reference
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower

    ref = load_reference(check_fcidump())
    pair = PairBasis(ref["orbitals"])
    shifts = load_fixed_shifts()
    s = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], pair.n), dtype=np.float64)
    i, j, d = pair.i, pair.j, pair.d
    diag = (i == j).astype(np.float64)
    m = np.asarray(ref["tei"][i[:, None], j[:, None], i[None, :], j[None, :]], dtype=np.float64)
    q = s[i, j]
    m += .5*(q[:, None]*diag[None, :] + diag[:, None]*q[None, :])
    m *= d[:, None]*d[None, :]
    return pair, m


def exact_error(pair, target, u, w):
    x = (w.swapaxes(1, 2) @ pair.feature(u)).reshape(-1, len(pair.i))
    return float(np.linalg.norm(x.T @ x - target))


def quantize(u, edges, bits):
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    x = u.reshape(-1, u.shape[-1]).copy()
    words = np.empty((len(x), len(edges)), dtype=np.int64)
    scale = 2**(bits-1)
    for k in range(len(edges)-1, -1, -1):
        p, q = edges[k]
        words[:,k] = np.rint(np.arctan2(x[:,q], x[:,p])/np.pi*scale).astype(np.int64)%(2*scale)
        x[:,p] = np.hypot(x[:,p], x[:,q])
        x[:,q] = 0.
    if not np.allclose(x[:,0], 1., rtol=0, atol=1e-10):
        raise ArithmeticError("Invalid unit-sphere tree chart.")
    uq = reconstruct_u_vectors(words/scale, edges).reshape(u.shape)
    return uq, words.reshape(*u.shape[:2], len(edges))


def fit(pair, target, u, w, edges, bits, mode, steps, cg_steps, damping):
    rows = []
    uq, word = quantize(u, edges, bits)
    err = exact_error(pair, target, u, w)
    errq = exact_error(pair, target, uq, w)
    best = (errq, uq.copy(), w.copy(), word.copy())
    initial = {"mode":mode, "continuous_e2_ha":err, "rounded_same_weights_e2_ha":errq}
    for t in range(steps):
        start = time.perf_counter()
        m = LocalModel(pair, u, w, mode)
        ex = m.x.T @ m.x - target
        base_sq = float(np.square(ex).sum())
        xe = m.x @ ex
        rhs = -m.xvjp(2.*xe)
        tick=0
        def count(_):
            nonlocal tick
            tick+=1
        op = LinearOperator((m.size,m.size),dtype=np.float64,
                            matvec=lambda z: m.normal(z)+damping*z)
        z, flag = cg(op,rhs,maxiter=cg_steps,rtol=1.e-5,callback=count)
        du,dw = m.physical_delta(z)
        limit = float(np.linalg.norm(du,axis=-1).max())
        scale = min(1., .50/max(limit,1.e-12))
        tries = []
        chosen = None
        for a in scale*np.asarray([1.,.5,.25,.125,.0625]):
            ut,wt = normalize(u+a*du), w+a*dw
            proposed = exact_error(pair,target,ut,wt)
            predicted = np.sqrt(m.linear_error_sq(a*z,base_sq,xe))
            tries.append({"step_scale":float(a),"predicted_linear_e2_ha":float(predicted),
                          "continuous_e2_ha": float(proposed)})
            if proposed < np.sqrt(base_sq)-1.e-9:
                chosen=(ut,wt,proposed)
                break
        row={"mode":mode,"step":t+1,"prior_continuous_e2_ha":float(np.sqrt(base_sq)),
             "cg_exit":int(flag),"cg_iterations":tick,"gradient_norm":float(np.linalg.norm(rhs)),
             "accepted":chosen is not None,"trials":tries,"seconds":time.perf_counter()-start}
        if chosen is None:
            rows.append(row)
            print(json.dumps(row),flush=True)
            break
        u,w,err = chosen
        uq,word = quantize(u,edges,bits)
        errq = exact_error(pair,target,uq,w)
        row["rounded_same_weights_e2_ha"] = errq
        if errq < best[0]:
            best=(errq,uq.copy(),w.copy(),word.copy())
        rows.append(row)
        print(json.dumps(row),flush=True)
    return initial,rows,best


def selftest():
    rng=np.random.default_rng(945)
    pair=PairBasis(7)
    u=normalize(rng.standard_normal((3,4,7)))
    w=rng.standard_normal((3,4,3))
    model=LocalModel(pair,u,w,"joint")
    z=rng.standard_normal(model.size)
    y=rng.standard_normal(model.x.shape)
    jv=model.xjvp(z)
    np.testing.assert_allclose(np.vdot(jv,y),np.vdot(z,model.xvjp(y)),rtol=1.e-11,atol=1.e-11)
    dz,dw=model.physical_delta(z)
    h=1.e-6
    xp=((w+h*dw).swapaxes(1,2)@pair.feature(normalize(u+h*dz))).reshape(model.x.shape)
    xm=((w-h*dw).swapaxes(1,2)@pair.feature(normalize(u-h*dz))).reshape(model.x.shape)
    np.testing.assert_allclose((xp-xm)/(2*h),jv,rtol=1.e-8,atol=1.e-8)
    dH=model.xh(jv)
    np.testing.assert_allclose(z@model.normal(z),np.square(dH).sum(),rtol=1.e-11,atol=1.e-11)
    a=rng.standard_normal((model.p,model.p))
    e=.5*(a+a.T)
    e0=float(np.square(e).sum())
    np.testing.assert_allclose(model.linear_error_sq(z,e0,model.x@e),np.square(e+dH).sum(),rtol=1.e-11)
    rot=rng.standard_normal((3,3,3))
    rot=rot-rot.swapaxes(1,2)
    dw=w@rot
    dx=(dw.swapaxes(1,2)@pair.feature(u)).reshape(model.x.shape)
    np.testing.assert_allclose(model.xh(dx),0.,atol=1.e-12)
    print("PASS: feature/weight finite differences; tangent adjoint; exact normal equation and linear loss; block orthogonal gauge null.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-npz",type=Path)
    p.add_argument("--tree-npz",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--modes",nargs="+",default=["joint","weights","orbitals"],
                   choices=["joint","weights","orbitals"])
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--cg-steps",type=int,default=16)
    p.add_argument("--damping",type=float,default=.02)
    p.add_argument("--bits",type=int,default=8)
    p.add_argument("--selftest",action="store_true")
    args=p.parse_args()
    if args.selftest:
        selftest()
        if args.out is None: return
    if args.seed_npz is None or args.tree_npz is None or args.out is None:
        p.error("--seed-npz, --tree-npz and --out are required for an experiment")
    with np.load(args.seed_npz,allow_pickle=False) as a:
        u=normalize(np.array(a["U"] if "U" in a.files else a["u"],dtype=np.float64))
        w=np.array(a["W"] if "W" in a.files else a["w"],dtype=np.float64)
    with np.load(args.tree_npz,allow_pickle=False) as a:
        edges=a["tree_edges"].copy()
    pair,target=target_fe()
    args.out.mkdir(parents=True,exist_ok=False)
    overview={"scope":"FeMoCo two-body diagnostic only; not a score, fit of native offset, one-body test, or ANGLE verification.",
              "seed_sha256":hashlib.sha256(args.seed_npz.read_bytes()).hexdigest(),
              "tree_archive_sha256":hashlib.sha256(args.tree_npz.read_bytes()).hexdigest(),
              "shape":list(w.shape),"brot":args.bits,"outer_steps":args.steps,
              "cg_steps":args.cg_steps,"damping":args.damping,"arms":{}}
    for m in args.modes:
        initial,rows,best=fit(pair,target,u.copy(),w.copy(),edges,args.bits,m,args.steps,args.cg_steps,args.damping)
        name=f"diagnostic-{m}.npz"
        err,uq,wq,words=best
        with (args.out/name).open("xb") as f:
            np.savez_compressed(f,u=uq,w=wq,words=words,tree_edges=edges,bits=args.bits)
        overview["arms"][m]={"initial": initial,"iterations":rows,
                              "best_rounded_same_weights_e2_ha":err,"diagnostic_archive":name}
        (args.out/"summary.json").write_text(json.dumps(overview,indent=2,allow_nan=False)+"\n")
        print(json.dumps({"completed":m,"best_rounded_e2_ha":err}),flush=True)


if __name__=="__main__":
    main()
