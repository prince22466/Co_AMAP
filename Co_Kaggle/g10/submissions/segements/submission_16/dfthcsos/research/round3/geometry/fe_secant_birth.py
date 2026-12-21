"""Finite PSD channel birth keeping the same FeMoCo b-bit orbitals and shape."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fe_veronese_gn import exact_error, target_fe


def birth(pair, target, u, w):
    w = w.copy()
    r, b, c = w.shape
    f = pair.feature(u)
    x = (w.swapaxes(1, 2) @ f).reshape((r*c, -1))
    v = [list(np.flatnonzero(~np.any(wg != 0., axis=0))) for wg in w]
    initial_slots = sum(map(len, v))
    err = exact_error(pair, target, u, w)
    p, s, q = np.linalg.svd(f, full_matrices=False)
    good = s > s[:, :1] * 1.e-6
    q[~good] = 0.
    inv = np.divide(1., s, out=np.zeros_like(s), where=good)
    pullback = p * inv[:, None, :]
    # Compressed local residuals for all resident orbital spans. They update
    # by rank one after each birth, avoiding repeated giant Gram evaluation.
    cy = (q.reshape(r*b, -1) @ target).reshape(q.shape)
    cx = (q.reshape(r*b, -1) @ x.T).reshape(r, b, r*c)
    residual = cy @ q.swapaxes(1, 2) - cx @ cx.swapaxes(1, 2)
    residual = .5 * (residual + residual.swapaxes(1, 2))
    births = []
    for _ in range(initial_slots):
        feasible = [g for g in range(r) if v[g]]
        if not feasible:
            break
        lamb, vec = np.linalg.eigh(residual[feasible])
        i = int(np.argmax(lamb[:, -1]))
        lam = float(lamb[i, -1])
        if lam <= 1.e-10:
            break
        g = feasible[i]
        eta = vec[i, :, -1]
        y = eta @ q[g]
        np.testing.assert_allclose(np.linalg.norm(y), 1.)
        c0 = v[g].pop(0)
        w[g, :, c0] = (pullback[g] @ eta) * np.sqrt(lam)
        np.testing.assert_allclose(w[g, :, c0] @ f[g], y*np.sqrt(lam), atol=1e-10)
        qi_y = q @ y
        residual -= lam * qi_y[:, :, None] * qi_y[:, None, :]
        births.append({"group": g, "channel": int(c0), "rayleigh_gain_ha": lam})
    final = exact_error(pair, target, u, w)
    improvement_squared = sum(a["rayleigh_gain_ha"]**2 for a in births)
    np.testing.assert_allclose(final**2, err**2 - improvement_squared, atol=1.e-11, rtol=1.e-11)
    return w, {"E2_in_ha": err, "E2_out_ha": final, "exactly_dormant_channels": initial_slots,
               "birth_count": len(births), "births": births}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    pair, target = target_fe()
    report = []
    for path in args.archive:
        name = path.parent.name
        with np.load(path, allow_pickle=False) as a:
            arrays = {k: a[k].copy() for k in ("u", "w", "words", "bits", "tree_edges")}
        arrays["w"], row = birth(pair, target, arrays["u"], arrays["w"])
        np.savez_compressed(args.out/f"{name}.npz", **arrays)
        row.update(archive=name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   RBC=list(arrays["w"].shape), brot=int(arrays["bits"]))
        print(json.dumps({k:v for k,v in row.items() if k != "births"}),flush=True)
        report.append(row)
        (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
