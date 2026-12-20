"""Compress Submission 14's FeMoCo channel dimension while preserving native offsets.

Run with the unchanged DFTHC-SOS verifier package on PYTHONPATH. This script
does not edit the verifier, ANGLE circuits, Givens tree or angle words. It
spends some of S14's allowed two-body residual budget to reduce state-prep
resources. The final candidate still needs the ordinary circuit verifier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dfthcsos.scoreinfra.dfthc_math import (
    evaluate_dfthc_angle_words,
    reconstruct_u_vectors,
    symmetric_from_lower,
)
from dfthcsos.scoreinfra.reference import (
    UPPER_ENERGY,
    check_fcidump,
    load_fixed_shifts,
    load_reference,
)


def pack_lower(tensor, i, j, weight):
    """Use a Frobenius-isometric symmetric-pair basis on both tensor sides."""
    return tensor[i[:, None], j[:, None], i[None, :], j[None, :]] * weight[:, None] * weight


def offset_basis(x, offset, c):
    """Retain the native offset axis exactly, then leading orthogonal X modes."""
    num_groups = len(x)
    retained = np.empty((num_groups, x.shape[1], c), dtype=np.float64)
    for r in range(num_groups):
        # If offset is zero the first coordinate is simply a fixed anchor.
        q = np.linalg.qr(offset[r, :, None], mode="complete")[0]
        u, _, _ = np.linalg.svd(q[:, 1:].T @ x[r], full_matrices=False)
        retained[r, :, 0] = q[:, 0]
        retained[r, :, 1:] = q[:, 1:] @ u[:, : c - 1]
    return retained


def refit_orthogonal_block(x, shifted_target, iterations=24, desired_error=0.0196):
    """Fit PSD covariance on off-axis columns; the offset axis is untouched.

    Optimize in an orthonormal physical X basis. Relative covariance
    eigenvalues stay in [1/4, 9/4], so tiny example channels cannot absorb an
    unbounded coefficient adjustment. Accept only decreasing exact
    Frobenius residuals; each trial preserves positive semidefiniteness.
    """
    r, columns, pairs = x.shape
    d = columns - 1
    xp = x[:, 1:]
    scale = np.linalg.norm(xp, axis=2)
    if np.any(scale <= 1e-14):
        raise ValueError("Degenerate retained channel; lower --channels")
    basis = xp / scale[:, :, None]
    flat = basis.reshape(-1, pairs)
    cov = np.eye(d)[None] * scale[:, None, :] ** 2
    constant = shifted_target - x[:, 0].T @ x[:, 0]

    def residual(trial):
        return constant - flat.T @ (trial @ basis).reshape(flat.shape)

    res = residual(cov)
    err = before = float(np.linalg.norm(res))
    accepted = 0
    for _ in range(iterations):
        grad = (flat @ res).reshape(r, d, pairs) @ basis.transpose(0, 2, 1)
        for step in (1, 0.5, 0.25, 0.125, 0.0625):
            mat = (cov + step * grad) / scale[:, :, None] / scale[:, None, :]
            eig, vec = np.linalg.eigh(mat)
            eig = np.clip(eig, 0.25, 2.25)
            opt = (vec * eig[:, None, :]) @ vec.transpose(0, 2, 1)
            opt = opt * scale[:, :, None] * scale[:, None, :]
            new_res = residual(opt)
            val = float(np.linalg.norm(new_res))
            if val < err - 1e-8:
                cov, res, err = opt, new_res, val
                accepted += 1
                break
        else:
            break
        if err < desired_error:
            break
    eig, vec = np.linalg.eigh(cov / scale[:, :, None] / scale[:, None, :])
    transform = (vec * np.sqrt(eig)[:, None, :]) @ vec.transpose(0, 2, 1)
    return transform, {"error_2_before_refit": before, "error_2_after_refit": err, "accepted_steps": accepted}


def build(source, channels, brot):
    r, b, original_c = source["W"].shape
    if not 2 <= channels <= original_c:
        raise ValueError("--channels must lie between 2 and the source C")
    n = source["U"].shape[-1]
    i, j = np.tril_indices(n)
    weight = np.where(i == j, 1.0, np.sqrt(2.0))
    ref = load_reference(check_fcidump())
    shifts = load_fixed_shifts()
    s = symmetric_from_lower(shifts["Hsym_lower"], n).astype(np.float64)
    beta = float(shifts["H1_I"]) - float(np.trace(s)) / 2
    target = pack_lower(ref["tei"], i, j, weight)
    packed_s = s[i, j] * weight
    packed_i = (i == j).astype(np.float64)
    target += 0.5 * (packed_s[:, None] * packed_i + packed_i[:, None] * packed_s)
    word_vectors = reconstruct_u_vectors(
        source["angle_words"] / (1 << (brot - 1)), source["tree_edges"]
    )
    u = word_vectors[n:].reshape(r, b, n)
    features = u[:, :, i] * u[:, :, j] * weight
    w = np.asarray(source["W"], dtype=np.float64)
    wb = np.asarray(source["H2_I"], dtype=np.float64)
    native = wb - w.sum(axis=1)
    x = np.einsum("rbc,rbp->rcp", w, features)
    p = offset_basis(x, native, channels)
    new_w = np.einsum("rbk,rkc->rbc", w, p)
    new_native = np.einsum("rk,rkc->rc", native, p)
    projected = np.einsum("rkp,rkc->rcp", x, p)
    if float(np.max(np.abs(new_native[:, 1:]))) > 1e-12:
        raise ArithmeticError("Offset-axis projection is not orthogonal")
    transform, trace = refit_orthogonal_block(projected, target)
    new_w[:, :, 1:] = new_w[:, :, 1:] @ transform
    new_wb = new_native + new_w.sum(axis=1)
    # Check offset contraction and norm directly before scoring. Their
    # preservation keeps the one-body target and the SOS gap unchanged.
    final_x = np.einsum("rbc,rbp->rcp", new_w, features)
    contraction = np.einsum("rc,rcp->p", native, x)
    final_contraction = np.einsum("rc,rcp->p", new_native, final_x)
    contraction_diff = float(np.linalg.norm(contraction - final_contraction))
    norm_diff = float(abs(np.linalg.norm(native) - np.linalg.norm(new_native)))
    if contraction_diff > 5e-10 or norm_diff > 5e-10:
        raise ArithmeticError("Native offset changed beyond float64 noise")
    metrics = evaluate_dfthc_angle_words(
        source["angle_words"],
        new_w,
        new_wb - new_w.sum(axis=1),
        s,
        beta,
        ref,
        brot=brot,
        tree_edges=source["tree_edges"],
        energy_upper=UPPER_ENERGY,
    )
    if (
        metrics["error_1"] > 0.020
        or metrics["error_2"] > 0.020
        or metrics["Lambda"] <= 49.0
        or metrics["E_gap"] <= 3.914898
        or not metrics["gap_in_domain"]
    ):
        raise ValueError(f"Candidate does not meet the numerical gates: {metrics}")
    candidate = {key: source[key] for key in ("U", "tree_edges", "angle_words", "H1_I", "Hsym_lower")}
    candidate.update(W=new_w, H2_I=new_wb)
    receipt = {
        "scope": "Word-level checks; replay the unchanged competition circuit verifier after assembly.",
        "shape": [r, b, channels],
        "brot": brot,
        **trace,
        "offset_contraction_difference": contraction_diff,
        "offset_norm_difference": norm_diff,
        "metrics": metrics,
    }
    return candidate, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Submission 14 dfthcsos/submission.npz")
    parser.add_argument("output", type=Path, help="new factorization NPZ")
    parser.add_argument("--channels", type=int, default=28)
    parser.add_argument("--brot", type=int, default=12)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Use a new output file; do not overwrite the baseline")
    with np.load(args.source, allow_pickle=False) as source:
        candidate, receipt = build(source, args.channels, args.brot)
    with args.output.open("xb") as file:
        np.savez(file, **candidate)
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
