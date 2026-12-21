"""Necessary chemistry screen for a fixed FeMoCo76o113e ANGLE dictionary.

Take the actual decoded vectors but relax the coefficient refit, offsets and
acceptance/score. The exact argument is evaluated in floating point, not
certified with intervals. A small bound does not imply feasibility.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigvalsh, qr
from scipy.sparse.linalg import LinearOperator, cg

REL_OFFICIAL = Path("competition_material/google-verifiable-quantum-circuit-compilation")


def target(g10, fcidump):
    sys.path.insert(0, str(g10 / REL_OFFICIAL))
    from dfthcsos.scoreinfra.reference import (
        FCIDUMP_SHA256,
        fcidump_sha256,
        load_fixed_shifts,
        load_reference,
    )
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower

    if fcidump_sha256(fcidump)[0] != FCIDUMP_SHA256:
        raise ValueError("FeMoCo FCIDUMP SHA-256 disagrees with the official digest")
    ref = load_reference(fcidump)
    N = ref["orbitals"]
    S = symmetric_from_lower(load_fixed_shifts()["Hsym_lower"], N).astype(np.float64)
    i, j = np.tril_indices(N)
    diag = (i == j).astype(np.float64)
    s = np.sqrt(2. - diag)
    S = S[i, j]
    G = ref["tei"][i[:, None], j[:, None], i[None, :], j[None, :]].copy()
    G += .5 * (S[:, None] * diag[None, :] + diag[:, None] * S[None, :])
    G *= s[:, None]
    G *= s[None, :]
    return N, i, j, s, G
def group_bound(comp,A_in,R,B):
    m=R*B
    U=np.concatenate([qr(A_in[:,r*B:(r+1)*B],mode='economic',check_finite=False)[0] for r in range(R)],axis=1)
    cond=float(np.linalg.cond(U))
    if cond>1.e6 or not np.isfinite(cond):
        return None
    UtU=(U.T@U).reshape(R,B,R,B).transpose(0,2,1,3)
    I=np.arange(R)
    b=(U.T@comp@U).reshape(R,B,R,B).transpose(0,2,1,3)[I,I]
    def normal(x):
        mx=np.einsum('rtij,tjk->rtik',UtU,x.reshape(R,B,B),optimize=True)
        return np.einsum('rtik,rtjk->rij',mx,UtU,optimize=True).ravel()
    steps=[0]
    def counter(_):
        steps[0]+=1
    x,info=cg(LinearOperator((R*B*B,R*B*B),matvec=normal),b.ravel(),rtol=1.e-10,maxiter=300,callback=counter)
    X=x.reshape(R,B,B)
    approximation=np.zeros_like(comp)
    for r in range(R):
        V=U[:,r*B:(r+1)*B]
        approximation+=V@X[r]@V.T
    z_guess=comp-approximation
    mid=U.T@z_guess@U
    for r in range(R):
        mid[r*B:(r+1)*B,r*B:(r+1)*B]=0.0
    dual=np.linalg.solve(U.T,np.eye(m))
    z=dual@mid@dual.T
    z=(z+z.T)*.5
    nz=float(np.linalg.norm(z))
    if nz==0: return None
    leakage=U.T@z@U
    d=float(np.linalg.norm(leakage.reshape(R,B,R,B).transpose(0,2,1,3)[I,I]))/nz
    lower=float(abs(np.vdot(z,comp))/nz)
    return dict(comp_lower=lower,dual_relative_leakage=d,coordinate_cond=cond,cg_info=int(info),cg_iters=steps[0])

def evaluate(path, bits, setup):
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

    N, i, j, s, G = setup
    g2 = float(np.vdot(G, G))
    with np.load(path, allow_pickle=False) as archive:
        if "W" in archive.files:
            w = archive["W"]
            words = archive["angle_words"][N:]
        else:
            w = archive["w"]
            words = archive["words"].reshape(-1, N-1)
        R, B, C = w.shape
        if not (1 <= bits <= 63 and words.shape == (R * B, N - 1)
                and np.issubdtype(words.dtype, np.integer)
                and not (words < 0).any() and not (words > (1 << bits) - 1).any()):
            raise ValueError("invalid two-body ANGLE words or precision")
        row = dict(path=str(path), shape=(R, B, C), bits=bits)
        if R * B >= len(s):
            return dict(row, skip="RB fills pair dimension; this implementation is for compact dictionaries")
        u = reconstruct_u_vectors(words / (1 << (bits - 1)), archive["tree_edges"])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    A = (u[:, i] * u[:, j] * s).T
    # Keep every column including any null directions: enlarging the subspace
    # is safe, while tolerance truncation could give a falsely strong claim.
    Q, RA = qr(A, mode="economic", check_finite=False)
    comp = Q.T @ (G @ Q)
    comp = (comp + comp.T) * .5
    e = eigvalsh(comp, check_finite=False)
    free2 = max(0., g2 - float(np.vdot(comp, comp)))
    pos = np.maximum(e, 0.)[::-1][: R * min(B, C)]
    ranked = np.sqrt(max(0., g2 - float(pos @ pos)))
    group = group_bound(comp, RA, R, B)
    if group:
        combine = np.sqrt(free2 + group["comp_lower"] ** 2)
    else:
        combine = None
    X = np.einsum("rbc,rbk->rck", w, A.T.reshape(R, B, -1), optimize=True).reshape(R * C, -1)
    return dict(row, unstructured_lower=np.sqrt(free2), psd_ranked_lower=ranked,
                grouped_lower=combine, group_witness=group, actual_e2=np.linalg.norm(G-X.T@X),
                pair_columns=Q.shape[1],
                orthogonality_fro=np.linalg.norm(Q.T@Q-np.eye(Q.shape[1])),
                dictionary_projection_fro=np.linalg.norm(A-Q@(Q.T@A)))


def self_test():
    # With one atom in each group and the full two-dimensional span,
    # arbitrary W generates diagonal matrices only.
    G = np.array([[3., 1.], [1., 3.]])
    out = group_bound(G, np.eye(2), 2, 1)
    assert np.isclose(out["comp_lower"], np.sqrt(2.))
    assert out["dual_relative_leakage"] < 1.e-13
    # Check that a group can represent its own cross terms.
    out = group_bound(G, np.eye(2), 1, 2)
    assert out is None or out["comp_lower"] < 1.e-12
    # Dual transform must obey the same lower bound in a skew atom basis.
    V = np.array([[1., .6], [0., .8]])
    model = V @ np.diag([3., 4.]) @ V.T
    z = np.array([[0., 1.], [1., -1.5]])
    z /= np.linalg.norm(z)
    out = group_bound(model + 2. * z, V, 2, 1)
    assert np.isclose(out["comp_lower"], 2.)
    assert out["dual_relative_leakage"] < 1.e-13
    print("frozen_dictionary self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g10", type=Path)
    parser.add_argument("--fcidump", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("tables", nargs="*", help="one or more NPZ:bits arguments")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.tables or args.g10 is None:
        parser.error("--g10 and at least one table are required")
    fcidump = args.fcidump or (args.g10 / REL_OFFICIAL / "dfthcsos/FeMoCo76o113e.fcidump")
    setup = target(args.g10, fcidump)
    for option in args.tables:
        f, brot = option.rsplit(":", 1)
        print(json.dumps(evaluate(Path(f), int(brot), setup), sort_keys=True, allow_nan=False),
              flush=True)


if __name__ == "__main__":
    main()

