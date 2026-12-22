"""Measure fixed-orbital FeMoCo chemistry headroom; never modify the official verifier.

Example: python chemistry_study.py --help
Requires numpy, scipy, kickmix (the unmodified competition verifier imports it).
Inputs must be trusted, local competition files; npz pickles are not loaded.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.linalg import eigh, eigvalsh, qr
from scipy.optimize import linear_sum_assignment


def rotation_bound(w, raw_identity):
    """Triangle inequality for the augmented coefficient matrix, summed over groups."""
    aug = np.concatenate((w, raw_identity[:, None, :]), axis=1)
    actual = np.sum(np.sum(abs(aug), axis=1) ** 2) / 4
    bound = np.sum(abs(aug @ aug.transpose(0, 2, 1))) / 4
    return {"actual": float(actual), "lower_bound": float(bound)}


def packed_pair_rows(u, p, q, scale):
    return u[..., p] * u[..., q] * scale


def two_sided_residual(target, features):
    # QR on deficient features may extend their span. Allowing extra dimensions
    # only makes the residual lower bound more optimistic, never overstates it.
    basis = qr(features.T, mode="economic", check_finite=False)[0]
    return float(np.linalg.norm(target - basis @ (basis.T @ target @ basis) @ basis.T))


def fit_channel_covariances(P, target, weights, channels, sweeps):
    """Block coordinate descent on positive semidefinite rank-C covariances."""
    R, B, D = P.shape
    if not (1 <= channels <= min(weights.shape[-1], B)):
        raise ValueError(f"channel count {channels} out of range")
    gram = P @ P.transpose(0, 2, 1)
    e, v = np.linalg.eigh(gram)
    if np.min(e) < 1e-10:
        raise ValueError(
            "the fixed dictionary is rank deficient; use a reduced physical basis"
        )
    inv = (v / np.sqrt(e[:, None, :])) @ v.transpose(0, 2, 1)
    sqrt = (v * np.sqrt(e[:, None, :])) @ v.transpose(0, 2, 1)
    basis = inv @ P  # orthonormal within each group
    cross = basis.reshape(-1, D) @ basis.reshape(-1, D).T
    cross = cross.reshape(R, B, R, B).transpose(0, 2, 1, 3).copy()
    a = sqrt @ weights
    current = a @ a.transpose(0, 2, 1)
    residual = (basis @ target) @ basis.transpose(0, 2, 1)
    for i in range(R):
        for j in range(R):
            if i != j:
                residual[i] -= cross[i, j] @ current[j] @ cross[i, j].T
    for _ in range(sweeps):
        for i in range(R):
            ev, vec = eigh(
                residual[i],
                subset_by_index=(B - channels, B - 1),
                driver="evr",
                check_finite=False,
            )
            new = (vec * np.maximum(ev, 0.0)) @ vec.T
            change = new - current[i]
            current[i] = new
            for j in range(R):
                if i != j:
                    residual[j] -= cross[j, i] @ change @ cross[j, i].T
    fitted = np.sum(basis.transpose(0, 2, 1) @ (current @ basis), axis=0)
    return float(np.linalg.norm(fitted - target)), inv @ current @ inv


def fit_offsets(
    coeffs,
    offset,
    features,
    base1,
    one,
    const_gap,
    p,
    q,
    scale,
    target_e1=0.019970,
    target_gap=3.914920,
):
    """Local identity-offset correction; reject if the actual one-body metrics miss."""
    zz = offset.copy()
    for _ in range(50):
        packed = zz.ravel() @ features
        m = np.empty_like(base1)
        m[p, q] = m[q, p] = packed / scale
        h = base1 - m
        ev, v = np.linalg.eigh(h)
        _, col = linear_sum_assignment(-abs(one @ v))
        aligned = one[np.argsort(col)]
        diff = (aligned.T * ev) @ aligned - h
        e1 = np.linalg.norm(diff)
        gap = const_gap + np.sum(abs(ev) - ev) + 0.5 * np.sum(zz**2)
        if e1 < target_e1 + 1e-9 and abs(gap - target_gap) < 1e-8:
            return zz
        de = ((v * np.sum((aligned @ diff) * aligned, axis=1)) @ v.T - diff) / e1
        dg = (v * (np.sign(ev) - 1)) @ v.T
        jac = np.stack(
            [-features @ (de[p, q] * scale), zz.ravel() - features @ (dg[p, q] * scale)]
        )
        rhs = np.array([min(0.0, target_e1 - e1), target_gap - gap])
        zz += (jac.T @ np.linalg.solve(jac @ jac.T, rhs)).reshape(zz.shape)
    raise RuntimeError("no one-body/gap margin found; candidate not emitted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verifier",
        type=Path,
        required=True,
        help="Directory holding the official dfthcsos/verify.py package",
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to S21 submission.npz"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for study.json"
    )
    parser.add_argument("--sweeps", type=int, default=150)
    parser.add_argument(
        "--channels", type=int, nargs="+", default=[45, 44, 43, 41, 39, 31]
    )
    parser.add_argument(
        "--write-robust",
        action="store_true",
        help="Produce a local, derived candidate NPZ; requires C45 fit",
    )
    parser.add_argument(
        "--exact-circuits",
        type=Path,
        help="Independently rebuilt exact XOR directory, NOT the original S21 circuits; run official verifier on robust.npz",
    )
    args = parser.parse_args()
    args.verifier = args.verifier.resolve()
    if args.sweeps < 1 or (args.exact_circuits is not None and not args.write_robust):
        parser.error(
            "--sweeps must be positive; --exact-circuits requires --write-robust"
        )
    sys.path.insert(0, str(args.verifier.parent))
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

    if not (args.verifier / "verify.py").is_file() or args.verifier.name != "dfthcsos":
        parser.error("--verifier must name the official dfthcsos directory")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.input, allow_pickle=False) as source:
        f = dict(source)
    model = load_inputs(args.input)
    w, z = model.w, model.W
    R, B, C = w.shape
    N = model.num_orbitals
    if (R, B, C, N) != (9, 127, 45, 76):
        raise ValueError("this study uses the S21 FeMoCo 7-bit instance only")
    if args.write_robust and C not in args.channels:
        parser.error("--write-robust requires the C45 fit")
    angles, edges = f["angle_words"], f["tree_edges"]
    p, q = np.tril_indices(N)
    scale = np.where(p == q, 1.0, np.sqrt(2.0))
    target = (
        model.ref["tei"][p[:, None], q[:, None], p[None, :], q[None, :]]
        * scale[:, None]
        * scale[None, :]
    )
    ident, sym = (p == q).astype(float), model.S[p, q] * scale
    target += 0.5 * (np.outer(ident, sym) + np.outer(sym, ident))
    singular = np.sort(abs(eigvalsh(target, driver="evd", check_finite=False)))[::-1]
    result = {
        "rotation_lambda2": rotation_bound(w, f["H2_I"]),
        "unrestricted_rank_lower_bound_ha": {
            str(R * c): float(np.linalg.norm(singular[R * c :]))
            for c in sorted(set(args.channels + [31, 32, 33]))
        },
        "rounded_span_lower_bound_ha": {},
        "fit_error_ha": {},
        "sweeps": args.sweeps,
    }
    for bits in (7, 6, 5):
        word = np.rint(angles / (2 ** (7 - bits))).astype(int) % (1 << bits)
        rows = reconstruct_u_vectors(word / (2 ** (bits - 1)), edges)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        feat = packed_pair_rows(rows[N:], p, q, scale)
        result["rounded_span_lower_bound_ha"][str(bits)] = two_sided_residual(
            target, feat
        )
        if bits == 7:
            P, one = feat.reshape(R, B, -1), rows[:N]
    for c in args.channels:
        err, fit = fit_channel_covariances(P, target, w, c, args.sweeps)
        result["fit_error_ha"][str(c)] = err
        if c == C and args.write_robust:
            aligned = []
            for block, original in zip(fit, w):
                ev, v = np.linalg.eigh(block)
                factor = v[:, -C:] * np.sqrt(np.maximum(ev[-C:], 0.0))
                u, _, vh = np.linalg.svd(factor.T @ original)
                aligned.append(factor @ (u @ vh))
            ww = w + 0.02 * (np.stack(aligned) - w)
            x = (ww.transpose(0, 2, 1) @ P).reshape(R * C, -1)
            base1 = (
                model.ref["h1_thc"]
                - 0.5 * model.ref["electrons"] * model.S
                + model.beta_1 * np.eye(N)
            )
            const_gap = (
                model.energy_upper
                - model.ref["ecore"]
                + model.ref["electrons"] * model.beta_1
            )
            zz = fit_offsets(ww, z, x, base1, one, const_gap, p, q, scale)
            if np.linalg.norm(x.T @ x - target) >= 0.02:
                raise RuntimeError("two-body gate not met; candidate not emitted")
            np.savez(
                args.output / "robust.npz", **{**f, "W": ww, "H2_I": zz + ww.sum(1)}
            )
    (args.output / "study.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.exact_circuits is not None:
        res = subprocess.run(
            [
                sys.executable,
                str(args.verifier / "verify.py"),
                str(args.output / "robust.npz"),
                str(args.exact_circuits),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        receipt = json.loads(res.stdout)
        if receipt["status"] != "PASS":
            raise RuntimeError(res.stdout)
        (args.output / "robust-official.json").write_text(res.stdout)


if __name__ == "__main__":
    main()
