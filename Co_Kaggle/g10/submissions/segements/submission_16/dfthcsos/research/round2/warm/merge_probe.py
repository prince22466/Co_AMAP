"""Warm, chemistry-only compression of multiple FeMoCo DFTHC groups.

Run against official fixed-shift physical inputs. The original source word
geometry supplies the starting points only. Group reconstruction is a
real numerical optimization of the exact shifted Coulomb-Gram residual.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import qr

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import load_reference, check_fcidump, load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower

N = 76
I, J = np.tril_indices(N)
D = np.where(I == J, 1., np.sqrt(2.))


def feature(u):
    return u[:, I] * u[:, J] * D


def unpack(v):
    m = np.empty((*v.shape[:-1], N, N))
    a = v / D
    m[..., I, J] = a
    m[..., J, I] = a
    return m


def choose_rows(features, coefficients, bmax, mandatory_shift=False):
    """Fast backward greedy removal with exact projection into retained span.

    The proxy at each elimination is the change in the physical local Gram,
    rather than the norm of the raw coefficient row or a singular-value cut.
    """
    g = features @ features.T
    epsilon = 1e-11
    gi = np.linalg.inv(g + epsilon * np.eye(len(g)))
    w = coefficients.copy()
    indices = np.arange(len(g))
    while len(indices) > bmax:
        invvar = 1. / np.maximum(np.diag(gi), epsilon)
        w2 = np.einsum("bc,bc->b", w, w)
        zz = w.T @ g @ w
        y2 = np.einsum("bc,bc->b", w @ zz, w)
        risk = invvar * (2 * y2 - invvar * w2 ** 2)
        if mandatory_shift:
            risk += .3 * invvar * w[:, 0] ** 2 * zz[0, 0]
        k = int(np.argmin(risk))
        keep = np.arange(len(risk)) != k
        ratios = gi[keep, k] / gi[k, k]
        w = w[keep] - ratios[:, None] * w[k]
        gi = gi[np.ix_(keep, keep)] - ratios[:, None] * gi[k, keep][None]
        g = g[np.ix_(keep, keep)]
        indices = indices[keep]
    return indices, w


def compact_initial(uu, ww, offsets, bmax, cmax):
    g = len(uu)
    b = uu.shape[1]
    c = ww.shape[2]
    u0 = uu.reshape(-1, N)
    w0 = np.zeros((g * b, g * c))
    for k in range(g):
        w0[k*b:(k+1)*b, k*c:(k+1)*c] = ww[k]
    offset0 = offsets.ravel()
    f0 = feature(u0)
    z = w0.T @ f0
    q, _ = np.linalg.qr(offset0[:, None], mode="complete")
    zrot = q[:, 1:].T @ z
    piv, _, _ = np.linalg.svd(zrot, full_matrices=False)
    t = np.column_stack((q[:, 0], q[:, 1:] @ piv[:, :cmax-1]))
    w0 = w0 @ t
    kept, w0 = choose_rows(f0, w0, bmax, mandatory_shift=True)
    return u0[kept], w0, z, offset0, t


def gap_term(z, woff, context):
    """Optional exact physical SOS-gap constraint and its gradient in pair space."""
    if context is None:
        return 0., 0.
    h1_other, gap_const, target_gap, strength = context
    h1 = h1_other - unpack(woff @ z)
    eig, vec = np.linalg.eigh(h1)
    neg = eig < 0.
    gap = gap_const - 2*eig[neg].sum()
    diff = gap-target_gap
    dgap = 2*woff[:,None]*feature(vec[:,neg].T).sum(axis=0)[None,:]
    return strength*diff**2, 2*strength*diff*dgap


def optimize(u, w, zref, offsetref, transform, global_correction, steps, shift_weight=.02, gap_context=None):
    b = len(u)
    c = w.shape[1]
    target_norm2 = float(np.sum((zref @ zref.T) ** 2))
    woff = offsetref @ transform
    shift_ref = offsetref @ zref
    correction_xref = zref @ global_correction if global_correction is not None else None
    local_base = target_norm2
    if correction_xref is not None:
        local_base += float(2 * np.sum(correction_xref * zref))
    initial = np.concatenate((u.ravel(), w.ravel()))

    def evaluate(x, compute_grad=True):
        raw = x[:b*N].reshape(b, N)
        length = np.linalg.norm(raw, axis=1, keepdims=True)
        u = raw / length
        w = x[b*N:].reshape(b, c)
        f = feature(u)
        z = w.T @ f
        a = z @ z.T
        cross = z @ zref.T
        v = float(np.sum(a * a) - 2 * np.sum(cross * cross) + local_base)
        extra = None
        if global_correction is not None:
            extra = z @ global_correction
            v -= float(2 * np.sum(z * extra))
        shift = woff @ z - shift_ref
        shift_err = float(np.linalg.norm(shift))
        gp,dgp=gap_term(z,woff,gap_context)
        penalty = shift_weight * shift_err ** 2 + gp
        if not compute_grad:
            return u, w, z, v, shift_err, penalty
        dz = 4 * (a @ z - cross @ zref) + (2 * shift_weight * woff[:, None]) * shift + dgp
        if extra is not None:
            dz -= 4 * extra
        dw = f @ dz.T
        gradmat = w @ dz
        dm = unpack(gradmat)
        du = 2 * (dm @ u[..., None])[..., 0]
        du -= np.einsum("bn,bn->b", u, du)[:, None] * u
        du /= length
        return (v + penalty) * 1e4, np.concatenate((du.ravel(), dw.ravel())) * 1e4

    before = evaluate(initial, False)
    fit = minimize(evaluate, initial, jac=True, method="L-BFGS-B",
                    options={"maxiter": steps, "ftol": 1e-10, "gtol": 1e-7, "maxcor": 12})
    after = evaluate(fit.x, False)
    return before, after, woff, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=12)
    parser.add_argument("--basis", type=int, default=60)
    parser.add_argument("--channels", type=int, default=46)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--screen", type=int, default=48)
    parser.add_argument("--pair", nargs=2, type=int, action="append", metavar=("I","J"),
                        help="Restrict the screen to specified pair(s)")
    parser.add_argument("--packcache", type=Path, help="Reuse separately verified packed target; official word metrics still needed")
    a = parser.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    source = np.load(a.source, allow_pickle=False)
    w = np.asarray(source["W"], dtype=np.float64)
    native = np.asarray(source["H2_I"], dtype=np.float64) - w.sum(axis=1)
    r, b, c = w.shape
    u0 = reconstruct_u_vectors(source["angle_words"] / 2**(a.bits - 1), source["tree_edges"])
    u = u0[N:].reshape(r, b, N)
    f = feature(u.reshape(-1, N)).reshape(r, b, -1)
    x = np.einsum("rbc,rbp->rcp", w, f)
    flat = x.reshape(r*c, -1)
    full_gram = flat.T @ flat
    if a.packcache:
        m = np.array(np.load(a.packcache, allow_pickle=False)["m"])
    else:
        integ = load_reference(check_fcidump())["tei"]
        sh = load_fixed_shifts()
        s = symmetric_from_lower(sh["Hsym_lower"], N).astype(np.float64)[I, J] * D
        diag = (I == J).astype(np.float64)
        m = integ[I[:, None], J[:, None], I[None, :], J[None, :]] * D[:, None] * D
        m += .5 * (s[:, None] * diag[None, :] + diag[:, None] * s[None, :])
    correction = m - full_gram
    base_err = float(np.linalg.norm(correction))
    print(json.dumps({"base_error_2":base_err,"shape":w.shape}),flush=True)
    # Rank pairs by physical overlap and disruption proxy, then check exact
    # globally-aware initial projection before spending nonlinear budget.
    cross = (flat @ flat.T).reshape(r, c, r, c)
    affinity = np.einsum("icjd,icjd->ij", cross, cross)
    norms = np.sqrt(np.diag(affinity))
    pairs = []
    for i in range(r):
        for j in range(i):
            cos = affinity[i, j] / (norms[i]*norms[j])
            risk = min(norms[i], norms[j]) * (1.-max(0., cos))**2
            pairs.append((risk, j, i, cos))
    pairs.sort()
    if a.pair:
        allowed={tuple(sorted(q)) for q in a.pair}
        pairs=[row for row in pairs if tuple(sorted(row[1:3])) in allowed]
        if len(pairs)!=len(allowed):
            raise ValueError("Invalid pair restriction")
    candidates = []
    for risk, i, j, cos in pairs[:a.screen]:
        u1,w1,zref,offsetref,p = compact_initial(u[[i,j]],w[[i,j]],native[[i,j]],a.basis,a.channels)
        trial = w1.T @ feature(u1)
        old = zref.T @ zref
        new = trial.T @ trial
        err = float(np.linalg.norm(correction + old - new))
        print(json.dumps({"screen_pair":[i,j],"physical_overlap":cos,"error_2":err}),flush=True)
        candidates.append((err, i,j,u1,w1,zref,offsetref,p))
    candidates.sort(key=lambda i:i[0])
    rows = []
    for err,i,j,u1,w1,zref,offsetref,p in candidates[:a.pairs]:
        first,last,offset,fit = optimize(u1,w1,zref,offsetref,p,correction,a.steps)
        saved = a.dir / f"merge-{i}-{j}.npz"
        np.savez_compressed(saved,u=last[0],w=last[1],offset=offset,
                            old_pair=np.array([i,j]),brot=a.bits)
        row = dict(pair=[i,j],before=float(np.sqrt(max(0.,base_err**2+first[3]))),
                   after=float(np.sqrt(max(0.,base_err**2+last[3]))),
                   shift_error=last[4],iterations=int(fit.nit),status=str(fit.message),file=saved.name)
        rows.append(row)
        print(json.dumps(row),flush=True)
    (a.dir/"summary.json").write_text(json.dumps({"baseline_error2":base_err,
        "new_local_shape":[a.basis,a.channels],"pair_results":rows},indent=2)+"\n")

if __name__ == "__main__":
    main()
