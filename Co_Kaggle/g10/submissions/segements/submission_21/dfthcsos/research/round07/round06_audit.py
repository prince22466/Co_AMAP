"""Independent audit of a relaxed FeMoCo orbital checkpoint; no submission produced."""
import hashlib
import json
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from dfthcsos.scoreinfra.reference import check_fcidump, load_fixed_shifts
from dfthcsos.verify import ERROR_2_THRESHOLD, QUBIT_CAP, heuristic_costs
from scipy.linalg import eigvalsh, svd


def packed_target(fcidump, n):
    """Parse chemist-order packed pairs directly from the official FCIDUMP."""
    p, q = np.tril_indices(n)
    size = len(p)
    with check_fcidump(fcidump).open() as f:
        for line in f:
            if "&END" in line:
                break
        # The official reader rounds two-body integrals to float32 before use.
        out = np.zeros((size, size), dtype=np.float32)
        count = 0
        for line in f:
            atoms = line.split()
            if len(atoms) != 5:
                raise ValueError(f"unexpected FeMoCo FCIDUMP row: {line!r}")
            if atoms[-1] == "0":
                continue
            a, b, c, d = (int(tok) - 1 for tok in atoms[1:])
            if not (0 <= b <= a < n and 0 <= d <= c < n):
                raise ValueError(f"unexpected FeMoCo pair order: {line!r}")
            i = a * (a + 1) // 2 + b
            j = c * (c + 1) // 2 + d
            out[i, j] = out[j, i] = float(atoms[0])
            count += 1
        if count != size * (size + 1) // 2:
            raise ValueError(f"expected all unique pairs, found {count} lines")
    # Orthonormal coordinates preserve the full-index Frobenius norm.
    scale = np.where(p == q, 1.0, math.sqrt(2.0))
    ident = (p == q).astype(float)
    shift = load_fixed_shifts()["Hsym_lower"].astype(np.float32).astype(float) * scale
    target = np.asarray(out, dtype=float) * scale[:, None] * scale[None, :]
    target += 0.5 * (ident[:, None] * shift + shift[:, None] * ident)
    return target, p, q, scale


def relaxed_audit(orbitals, target, p, q, scale, shape):
    r, b, c = shape
    if orbitals.shape != (r, b, 76):
        raise ValueError(f"wrong orbital shape: {orbitals.shape}")
    x = orbitals.reshape(-1, 76)
    norms = np.linalg.norm(x, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("nonfinite or zero-norm orbitals")
    u = x / norms[:, None]
    atoms = (u[:, p] * u[:, q]) * scale
    _, singular, vh = svd(atoms, full_matrices=False, check_finite=False, lapack_driver="gesdd")
    tol = max(atoms.shape) * np.finfo(atoms.dtype).eps * singular[0]
    keep = singular > tol
    qbasis = vh[keep].T
    # Positive sums of orthogonal residual blocks, not subtraction between norms.
    cross = target @ qbasis
    core = qbasis.T @ cross
    residual_left = target - qbasis @ cross.T
    residual_left_cross = cross - qbasis @ core
    unconstrained_error = float(np.hypot(
        np.linalg.norm(residual_left), np.linalg.norm(residual_left_cross)
    ))
    eigen = eigvalsh(core, check_finite=False)
    # Still permits mixing across all groups, but enforces the total #channels
    # and PSD. The nearest PSD/rank cut keeps the largest positive eigenvalues.
    rank_cap = r * c
    discarded = eigen[: max(len(eigen) - rank_cap, 0)]
    discarded_negative_retained = np.minimum(eigen[len(discarded):], 0.)
    psd_tail = np.hypot(np.linalg.norm(discarded), np.linalg.norm(discarded_negative_retained))
    psd_relaxed = float(np.hypot(unconstrained_error, psd_tail))
    return {
        "shape": list(shape), "max_orbital_unit_norm_deviation": float(max(abs(norms - 1.0))),
        "dictionary_rank": int(sum(keep)), "dict_sigma_min": float(singular[-1]),
        "dict_sigma_max": float(singular[0]), "rank_tolerance": float(tol),
        "E2_threshold_hartree": ERROR_2_THRESHOLD,
        "E2_unrestricted_global_covariance_hartree": unconstrained_error,
        "E2_best_global_PSD_rank_414_hartree": psd_relaxed,
        "projected_core_PSD_rank_414_tail_hartree": float(psd_tail),
        "scope": "Necessary bounds for these real orbitals only; group, words, E1, Lambda and E_gap are not validated.",
    }


def envelope(shape, reference_score, lambda_reference, anchor):
    n = 76
    r, b, c = shape
    selection = (n + r*b - 1).bit_length()
    cap = reference_score / 15
    results = []
    for bits, batch in [
        (7, 1), (7, 4), (7, 5), (7, 6), (7, 8),
        (8, 5), (9, 5), (10, 5), (11, 5), (12, 5), (13, 5), (14, 5),
    ]:
        he = heuristic_costs(n, r, b, c, bits)
        persist = bits * batch
        workspace_max = QUBIT_CAP - selection - persist
        if workspace_max < 0:
            continue
        scored_q = he["persistent_qubits"] + persist + max(he["temporary_qubits"], workspace_max)
        q_floor = he["qubits"] + persist
        if q_floor != scored_q:
            raise ValueError("reference envelope assumes workspace sharing at all valid widths")
        t_cap = (cap / (lambda_reference * scored_q) - he["toffoli"]) / 2
        anchor_score = lambda_reference * scored_q * (he["toffoli"] + 2 * anchor)
        results.append({
            "bits": bits, "batch": batch, "max_angle_work": workspace_max,
            "Q_scored": scored_q, "T_heuristic": he["toffoli"],
            "T_lookup_per_pass_cap": t_cap,
            "T_lookup_per_pass_floor_for_integer_count": math.floor(t_cap),
            "speedup_if_reference_lookup_cost_and_lambda_unchanged": reference_score / anchor_score,
            "lambda_cap_if_reference_lookup_cost_unchanged": cap / (scored_q * (he["toffoli"] + 2 * anchor)),
        })
    return {
        "shape": list(shape), "selection": selection, "S14_reference_score": reference_score,
        "score_cap_at_15x": cap, "assumed_lambda_eff": lambda_reference,
        "anchor_lookup_toffoli_per_pass_other_dictionary": anchor,
        "scope": "Conditional resource ceilings, not computed energy, attainable lookup cost or verifier results.",
        "cases": results,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fcidump", type=Path, required=True)
    parser.add_argument("--orbitals", type=Path, required=True)
    parser.add_argument("--reference-receipt", type=Path, required=True)
    parser.add_argument("--lookup-anchor-receipt", type=Path, required=True)
    args = parser.parse_args()
    orbitals = np.load(args.orbitals, allow_pickle=False)
    ref = json.loads(args.reference_receipt.read_text())
    anchor = json.loads(args.lookup_anchor_receipt.read_text())
    if ref["status"] != "PASS" or anchor["status"] != "PASS":
        parser.error("reference and lookup receipts must be ordinary verifier passes")
    shape = 18, 63, 23
    t, p, q, scale = packed_target(args.fcidump, 76)
    audit = relaxed_audit(orbitals, t, p, q, scale, shape)
    audit["orbital_checkpoint_sha256"] = hashlib.sha256(args.orbitals.read_bytes()).hexdigest()
    audit["resources_if_assumptions_hold"] = envelope(
        shape, ref["score"], anchor["lambda_eff"], anchor["resources"]["angles_toffoli_per_pass"]
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
