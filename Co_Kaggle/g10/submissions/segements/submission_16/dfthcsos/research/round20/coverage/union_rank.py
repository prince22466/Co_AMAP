"""Diagnostic oracle: best rank-limited PSD matrix in the decoded union of group rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh, qr


def solve(target, features, caps):
    # Thin QR (even for dependent features) intentionally enlarges the model
    # rather than discarding small singular directions. For a fit supported on
    # this union, PTP's eigentruncation is the relaxed optimum.
    q, _, _ = qr(features.T, mode="economic", pivoting=True, check_finite=False)
    kt = q.T @ target
    h = kt @ q
    l = np.maximum(eigvalsh((h+h.T)*.5, check_finite=False), 0)[::-1]
    frob_sq = lambda z: float(np.vdot(z, z))
    p = q @ h
    cross_sq = frob_sq(kt.T - p)
    # P-perp T P-perp derived from ||T||, with explicit cross term.
    outside_sq = max(0., frob_sq(target) - frob_sq(h))
    both_outside_sq = max(0., outside_sq - 2*cross_sq)
    tails = {str(c): float(np.sqrt(outside_sq + np.dot(l[c:], l[c:]))) for c in caps}
    return dict(union_columns=q.shape[1], max_basis_error=float(np.max(np.abs(q.T@q-np.eye(q.shape[1])))),
                relative_row_projection_error=float(np.linalg.norm(features.T-q@(q.T@features.T))/np.linalg.norm(features)),
                outside_floor_Ha=float(np.sqrt(outside_sq)), cross_Ha=float(np.sqrt(2*cross_sq)),
                both_outside_Ha=float(np.sqrt(both_outside_sq)), floor_by_rank_Ha=tails)


def main():
    from quantized_pursuit import read_target
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path); p.add_argument("output",type=Path)
    p.add_argument("archives",type=Path,nargs="+")
    a=p.parse_args()
    digest=lambda file: sha256(file.read_bytes()).hexdigest()
    t,pair,edges=read_target(a.s14)
    out={"source_sha256":digest(a.s14),"threshold_Ha":.02,"cases":[]}
    pooled=[]
    for path in a.archives:
        with np.load(path,allow_pickle=False) as d:
            r,b,c=d["w"].shape
            u=reconstruct_u_vectors(d["actual"][pair.n:]/(1<<(int(d["bits"])-1)),edges)
            np.testing.assert_allclose(u.reshape(r,b,-1),d["u"],rtol=0.,atol=5.e-14)
            f=pair.feature(u)
            x=(d["w"].transpose(0,2,1)@f.reshape(r,b,-1)).reshape(r*c,-1)
        pooled.append(f)
        row=solve(t,f,sorted({290,300,320,r*c,r*b}))
        row.update(archive=path.parent.name,sha256=digest(path),shape=[r,b,c],
                   fitted_E2_Ha=float(np.linalg.norm(t-x.T@x)))
        assert max(row["max_basis_error"],row["relative_row_projection_error"])<1.e-10
        assert row["floor_by_rank_Ha"][str(r*c)]<=row["fitted_E2_Ha"]+1.e-8
        out["cases"].append(row)
        print(row,flush=True)
    union = np.unique(np.concatenate(pooled, axis=0), axis=0)
    out["pooled_rows_after_exact_deduplication"] = len(union)
    out["pooled_relaxation"] = solve(t, union, [290,300,320,len(union)])
    print(out["pooled_relaxation"],flush=True)
    a.output.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
