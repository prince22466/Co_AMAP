"""FeMoCo projection/coverage diagnostic for sparse Givens atom dictionaries."""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from scipy.linalg import eigvalsh
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
from dfthcsos.scoreinfra.reference import (
    check_fcidump, load_fixed_shifts, load_reference, UPPER_ENERGY,
)

ERR = 0.020
GAP = 3.914898
FLOOR_SCORE = 3355599588.3155375 / 30


def pair_target():
    ref = load_reference(check_fcidump())
    n = ref["orbitals"]
    shift = load_fixed_shifts()
    s = symmetric_from_lower(shift["Hsym_lower"], n).astype(float)
    beta = float(shift["H1_I"]) - float(np.trace(s)) / 2
    i,j = np.tril_indices(n)
    diag = i == j
    scale = np.where(diag, 1, np.sqrt(2.))
    t = ref["tei"][i[:, None], j[:, None], i[None, :], j[None, :]].astype(float)
    packed_s = s[i,j]
    t += .5*(packed_s[:,None]*diag[None,:] + diag[:,None]*packed_s[None,:])
    t *= scale[:,None]*scale[None,:]
    return t, diag, n, math.sqrt(GAP*(ref["ecore"]-ref["electrons"]*beta-UPPER_ENERGY))


def coverage(t, diag):
    # A missing row is zero in both the approximate X and its Gram, so
    # every squared entry of that row contributes to the actual residual.
    off = np.flatnonzero(~diag)
    norm2 = np.sum(t[off]**2, axis=1)
    order = off[np.argsort(-norm2, kind="stable")]
    residual_lb = np.sqrt(np.r_[np.cumsum(np.sort(norm2)),0.0][np.r_[np.arange(len(norm2)-1,-1,-1),len(norm2)]])
    # After k retained rows, the omitted contribution is the len-k
    # smallest off-diagonal row energies. The final k has no omission.
    minimum = int(np.flatnonzero(residual_lb <= ERR)[0])
    rows = {str(k):float(residual_lb[k]) for k in sorted({0,128,256,320,512,768,1024,1536,2048,minimum-1,minimum})
            if 0 <= k < len(residual_lb)}
    return minimum, order, rows


def project(t, idx, cap):
    ts = t[np.ix_(idx, idx)]
    eig = eigvalsh(ts, check_finite=False)
    pos = eig[eig > 0][::-1][:cap]
    e2sq = np.square(t).sum() - np.square(pos).sum()
    return float(np.sqrt(max(0., e2sq)))


def resources(r,b,c,n,precision,normalization):
    v = SpinFreeData_V1(r,b,c,n,10,precision)
    o, i = v.outer_state_prep_qubit_cost(), v.inner_state_prep_qubit_cost()
    tofs = v.outer_state_prep()+v.inner_state_prep()+v.givens_rotations()
    qubits = o["persistent"]+i["persistent"]+max(o["temporary"], i["temporary"])+precision
    return {"R":r,"B":b,"C":c,"brot":precision,"T":tofs,"Q":qubits,"zero_lookup_cost_floor":tofs*qubits*normalization}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    arg = parser.parse_args()
    t, diag, n, normalization = pair_target()
    min_pairs, order, rows = coverage(t, diag)
    shapes = [(14,21,21),(27,16,11),(10,40,32),(16,36,20),(9,127,45),(65,60,28)]
    support = {
        str(s):math.ceil(min_pairs/math.comb(s,2)) for s in range(2,7)
    }
    shape_rows = []
    for r,b,c in shapes:
        shape_rows.append({"R":r,"B":b,"C":c,"atoms":r*b,
                           "two_sparse_e2_floor":float(np.sqrt(np.sum(t[order[min(r*b,len(order)):]]**2))),
                           "min_maximum_support_from_pair_count": min(s for s in range(2,n+1)
                                                                        if r*b*math.comb(s,2)>=min_pairs)})
    selected = []
    for k in (214,320,512,768,1024,1536,2048,2560,len(order)):
        idx = np.r_[np.flatnonzero(diag),order[:k]]
        best_error = project(t,idx,320)
        selected.append({"offdiag_coordinates":k,"basis_atoms":len(idx),"rank_cap":320,
                         "exact_optimal_psd_error_in_chosen_span":best_error,
                         "R1_b3_conditional_floor":resources(1,len(idx),320,n,3,normalization)})
    receipt = {
        "scope": "Fixed FeMoCo operator; only sparse-atom structural bounds and an optimistic one-group projection. No candidate submission or angle lookup.",
        "target_cost":FLOOR_SCORE, "molecular_error_2_gate":ERR,
        "pair_basis": "symmetric Frobenius-isometric, diag and sqrt(2) off-diagonal",
        "minimum_covered_offdiagonal_pairs_from_row_energy":min_pairs,
        "max_support_s_necessary_atom_count":support,
        "best_possible_omitted_row_error_by_offdiagonal_coverage":rows,
        "shape_checks":shape_rows,
        "three_bit_chemistry_projection_screen":selected,
        "note": ("Every u with at most s nonzero orbitals touches at most binom(s,2) distinct off-diagonal pair coordinates. "
                 "The projection screen keeps all diagonal coordinates and k off-diagonal coordinates sorted by row energy. "
                 "The chart e_i and (e_i+e_j)/sqrt(2) spans those coordinates with three-bit Givens angles on a star. "
                 "Projection and PSD truncation are optimal only in each selected span. The error ignores the one-body and gap gates. "
                 "Resource costs grant free ANGLE, 1 live word and the valid molecular normalization lower bound."),
    }
    with arg.out.open("x", encoding="utf-8") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(receipt,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
