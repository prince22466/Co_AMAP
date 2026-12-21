"""Optimistic resource floors from the *fixed FeMoCo molecular Hamiltonian*.

This is not a synthesis or a candidate. Angle oracle Toffolis are set to
zero for resource bounds; mathematical and accuracy assumptions are stated
in outputs. Reads the published, hash-checked FCIDUMP and fixed shift.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigvalsh

REL_KAGGLE = Path("competition_material/google-verifiable-quantum-circuit-compilation")


def calculate(g10, fcidump, s14_receipt, tails):
    sys.path.insert(0, str(g10 / REL_KAGGLE))
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
    from dfthcsos.scoreinfra.reference import (
        UPPER_ENERGY, FCIDUMP_SHA256, fcidump_sha256, load_reference, load_fixed_shifts,
    )
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
    if fcidump_sha256(fcidump)[0] != FCIDUMP_SHA256:
        raise ValueError(f"{fcidump} does not match the published reference digest")
    ref = load_reference(fcidump)
    N, eta, ecore = ref["orbitals"], ref["electrons"], ref["ecore"]
    Sbeta = load_fixed_shifts()
    S = symmetric_from_lower(Sbeta["Hsym_lower"], N).astype(np.float64)
    beta = float(Sbeta["H1_I"]) - .5 * float(np.trace(S))
    lo, hi = np.tril_indices(N)
    p = lo.size
    identity = (lo == hi).astype(np.float64)
    scale = np.sqrt(2. - identity)
    S_flat = S[lo, hi]
    H = ref["tei"][lo[:, None], hi[:, None], lo[None, :], hi[None, :]].copy()
    H += .5 * (S_flat[:, None] * identity[None, :] + identity[:, None] * S_flat[None, :])
    trace_H = float(identity @ H @ identity)
    H *= scale[:, None]
    H *= scale[None, :]
    # Spectra in an orthonormal symmetric pair basis. The Frobenius
    # distance here is the full four-index Frobenius distance.
    spectrum = eigvalsh(H, check_finite=True)
    eps = 0.020
    neg_res = float(np.linalg.norm(spectrum[spectrum < 0]))
    positive = spectrum[spectrum > 0][::-1]
    losses = np.sqrt(np.r_[np.cumsum(positive[::-1] ** 2)[::-1], 0.] + neg_res**2)
    where = np.flatnonzero(losses <= eps)
    m = int(where[0]) if where.size else None
    def fixed_tensor(i, j, k, l):
        return ref["tei"][i, j, k, l] + .5 * (S[i, j] * (k == l) + S[k, l] * (i == j))

    def reshuffled_tail(*, antisymmetric):
        r, s = np.tril_indices(N, -1 if antisymmetric else 0)
        i,j,k,l = r[:,None], s[:,None], r[None,:], s[None,:]
        matrix = fixed_tensor(i,k,j,l) + (-1 if antisymmetric else 1) * fixed_tensor(i,l,j,k)
        if not antisymmetric:
            d = np.where(r == s, 2.**-.5, 1.)
            matrix *= d[:,None]; matrix *= d[None,:]
        spectrum = eigvalsh(matrix, check_finite=True)
        magnitudes = np.sort(np.abs(spectrum))
        # Residual of the best rank-k (not required PSD) approximation.
        return np.sqrt(np.r_[0., np.cumsum(magnitudes**2)][::-1])

    antisym_tail = reshuffled_tail(antisymmetric=True)
    sym_tail = reshuffled_tail(antisymmetric=False)
    m_anti = int(np.flatnonzero(antisym_tail <= eps)[0])
    m_sym = int(np.flatnonzero(sym_tail <= eps)[0])
    d0 = float(UPPER_ENERGY - ecore + eta * beta)
    h_trace = float(np.trace(ref["h1_thc"] - (eta/2) * S + beta * np.eye(N)))
    # F=2*Lambda-Egap = ||eig(h1')||_1 + trace(h1_const) - d0
    #        + sum_i [(|H2_I|+||w||_1)^2/2-Wshift^2/2-Wshift*sum(w)].
    # Since H2_I = Wshift + sum(w), the last bracket is at least (sum(w))**2.
    # Competition Frobenius error_2 implies sum_i (sum(w))**2 >= <I,H I> - N*eps.
    F_floor = max(-d0, h_trace - d0 + max(0., trace_H - N * eps))
    E_floor = 3.914898
    lam_combined = None
    if F_floor > 0:
        lam_combined = math.sqrt(min(F_floor*max(E_floor,98.-F_floor),
                                     E_floor*max(F_floor,98.-E_floor)))
    nr, nb, nc = np.load(g10/"submissions/segements/submission_14/dfthcsos/submission.npz",
                         allow_pickle=False)["W"].shape

    def resource_floor(R,B,C,bro):
        mod = SpinFreeData_V1(R,B,C,N,10,bro)
        outer, inner = mod.outer_state_prep_qubit_cost(), mod.inner_state_prep_qubit_cost()
        # One live angle word (J=1), and zero ANGLES Toffolis/temporaries.
        Q = outer["persistent"] + inner["persistent"] + bro + max(outer["temporary"], inner["temporary"])
        T = mod.outer_state_prep() + mod.inner_state_prep() + mod.givens_rotations()
        return [T,Q]

    s14 = None
    if s14_receipt:
        s14 = json.loads(s14_receipt.read_text())
        if s14["status"] != "PASS":
            raise ValueError("S14 benchmark not accepted")
    target = s14["score"]/30 if s14 else None
    fixed = []
    for bro in range(1, 129 - math.ceil(math.log2(N + nr * nb))):
        try:
            T,Q = resource_floor(nr, nb, nc, bro)
        except ValueError:
            continue
        fixed.append({"bits":bro,"toffolis":T,"qubits":Q,"tq":T*Q,
                      "floor_with_any_lambda":lam_combined*T*Q if lam_combined else None,
                      "floor_with_S14_lambda":s14["lambda_eff"]*T*Q if s14 else None,
                      "max_permitted_lambda":target/(T*Q) if target else None})
    if tails is not None:
        np.savez(tails, antisymmetric=antisym_tail, symmetric=sym_tail, chemist_psd=losses)
    return {
        "reshuffled_rank": {"antisymmetric": m_anti, "symmetric": m_sym,
                            "joint_norm_squared_bound_available": True,
                            "minimum_anti_error_rank_0": float(antisym_tail[0]),
                            "minimum_anti_error_near_boundary": [float(antisym_tail[m_anti-1]), float(antisym_tail[m_anti])],
                            "minimum_sym_error_near_boundary": [float(sym_tail[m_sym-1]), float(sym_tail[m_sym])]},
        "scope": "Fixed FeMoCo molecular Hamiltonian. Spectral PSD relaxations and resource bounds, not a candidate or verified score.",
        "N": N, "rank_floor": m, "minimum_negative_eigenvalue": float(spectrum[0]),
        "rank_floor_details": {"best_error_by_rank":{str(k):float(losses[k]) for k in sorted(
            set([0,256,512,1024,1536,2048,2500]+([m-1,m,m+1] if m is not None else []))) if 0<=k<len(losses)},
                               "negative_spectral_residual":neg_res,
                               "eigenvalues_ge_1e_8":int((positive>=1e-8).sum())},
        "two_body_pair_shape": list(H.shape),
        "2Lambda_minus_gap_lower_bound": F_floor,
        "normalization_lower_bound": lam_combined,
        "fixed_args": {"ecore":ecore,"beta_1":beta,"eta":eta,"d0":d0,
                       "trace_h1_const":h_trace,"identity_contraction_H":trace_H,"max_error_contraction":N*eps},
        "s14_shape": [nr,nb,nc],"s14_score":s14["score"] if s14 else None,
        "s14_divided_by_30":target,
        "fixed_S14_shape_J1_zero_oracle":fixed,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10",type=Path,required=True)
    p.add_argument("--fcidump",type=Path,required=True)
    p.add_argument("--s14-receipt",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tails",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(calculate(a.g10,a.fcidump,a.s14_receipt,a.tails), indent=2, allow_nan=False)+"\n")
    print(a.out.read_text(),end="")


if __name__=="__main__":
    main()
