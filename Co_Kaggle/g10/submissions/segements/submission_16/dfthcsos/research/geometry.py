"""Cross-check numerical shape screens against the shipped resource model."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10", type=Path, required=True)
    p.add_argument("--floors", type=Path, required=True)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--public-verifier-receipt", type=Path)
    p.add_argument("--summary", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.g10 / "competition_material/google-verifiable-quantum-circuit-compilation"))
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
    d = json.loads(a.floors.read_text())
    target = d["s14_divided_by_30"]
    lambda_lb = d["normalization_lower_bound"]

    def heur(r,b,c,bits,j):
        m = SpinFreeData_V1(r,b,c,76,10,bits)
        oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
        T = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
        Q = oq["persistent"] + iq["persistent"] + max(oq["temporary"], iq["temporary"]) + j*bits
        return T,Q

    def floor(r,b,c,bits,j):
        T,Q = heur(r,b,c,bits,j)
        return dict(R=r,B=b,C=c,bits=bits,J=j,angle_rows=76+r*b, T_heuristic=T,Q_optimistic=Q,
                    score_floor=lambda_lb*T*Q,approx_lookup_budget=target/(lambda_lb*Q)-T)

    rows = []
    with a.grid.open() as f:
        for x in csv.DictReader(f, delimiter=" "):
            ri = {k:int(x[k]) for k in ["bits","J","R","B","C","rows","T_heuristic","Q_shared","TQ"]}
            ft=floor(ri["R"],ri["B"],ri["C"],ri["bits"],ri["J"])
            assert (ft["T_heuristic"],ft["Q_optimistic"]) == (ri["T_heuristic"],ri["Q_shared"]), (x,ft)
            tt=ft["T_heuristic"]
            if x["kind"]=="ordinary_unary_estimate":
                tt += 2*math.ceil(75/ri["J"])*(ft["angle_rows"]-2)
            assert ri["TQ"] == tt*ft["Q_optimistic"], x
            rows.append({**ft,"kind":x["kind"],"score_at_modeled_cost":lambda_lb*ri["TQ"]})

    # Verify normalized sym/skew blocks for a small exact synthetic example:
    # full tensor is symmetric under simultaneous swap on row and column
    # pair axes, and splitting those axes retains squared Frobenius norm.
    rng=np.random.default_rng(20261220)
    n=8
    U=rng.normal(size=(4,n,3))
    weights=rng.normal(size=(4,6,3))
    X=np.einsum("rpa,rca,rqa->rcpq",U,weights,U)
    H=np.einsum("rcpq,rcij->pqij",X,X)
    tails=[]
    bounds=[]
    for parity in (-1,1):
        p0,q0=np.tril_indices(n,-1 if parity<0 else 0)
        i,j,k,l=p0[:,None],q0[:,None],p0[None,:],q0[None,:]
        matrix=H[i,k,j,l]+parity*H[i,l,j,k]
        if parity==1:
            raw=np.where(p0==q0,2**-.5,1.)
            matrix*=raw[:,None]; matrix*=raw[None,:]
        bnd=4*(3*(3+parity)//2)
        assert np.linalg.matrix_rank(matrix) <= bnd
        tails.append(float(np.linalg.norm(matrix)**2))
        bounds.append(bnd)
    assert np.isclose(sum(tails),np.linalg.norm(H)**2,rtol=1e-14)
    
    assert target == d["s14_score"]/30
    pub = None
    if a.public_verifier_receipt:
        r=json.loads(a.public_verifier_receipt.read_text())
        assert r["status"]=="PASS" and r["brot"]==7
        assert r["resources"]["heuristic_toffoli"]==heur(9,127,45,7,5)[0]
        pub={"reported_locally":{k:r[k] for k in ["score","lambda_eff","toffoli_count","num_qubits","brot","batch_size"]},
             "if_angles_free":[floor(9,127,45,7,j) for j in [1,2,5]]}
    detail={
        "scope": "FeMoCo data only. Necessary rank/resource bounds, not a certificate of attainable fits or public leaderboard score.",
        "target": target,
        "baseline_score": d["s14_score"],
        "strict_lambda_eff_floor":lambda_lb,
        "rank_floor_shifted_chemist":d["rank_floor"],
        "rank_floor_reshuffled_sym":d["reshuffled_rank"]["symmetric"],
        "rank_floor_reshuffled_anti":d["reshuffled_rank"]["antisymmetric"],
        "fixed_S14_shape_minimum_over_brot":min(d["fixed_S14_shape_J1_zero_oracle"],key=lambda x:x["tq"]),
        "public_shape":pub,
        "example_rank_relaxed_shapes":[floor(14,21,21,7,j) for j in [1,5,8]]+[floor(27,16,11,7,j) for j in [1,5,8]],
        "best_full_ordinary_unary_estimate_in_integer_box":min([x for x in rows if x["kind"]=="ordinary_unary_estimate"],
                                                            key=lambda x:x["score_at_modeled_cost"]),
        "cost_model_crosschecked_rows":len(rows),
        "box": {"R":[1,512],"B":[2,192],"C":[1,128],
                "bits":[5,6,7,8,9,10,11,12,13,14,16],"J":"all angle-width-feasible batch sizes up to 75"},
        "norm_identity_crosschecked":True,
    }
    a.summary.write_text(json.dumps(detail,indent=2,allow_nan=False)+"\n")
    print(a.summary.read_text(),end="")


if __name__=="__main__":
    main()
