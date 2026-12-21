"""Original fixed FeMoCo, same continuous control rounded across precisions.

Only two-body chemistry. Atom words stay fixed during the separate one-sweep
coefficient refit; no circuits are built or scored.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import fit_block, quantize, read_target


def metrics(target, p, e, u, w, bits):
    R, B, C = w.shape
    words, decoded = quantize(u.reshape(-1, p.n), e, bits)
    f = p.feature(decoded).reshape(R,B,-1)
    x = np.einsum("rbc,rbk->rck",w,f,optimize=True)
    residual = target - x.reshape(R*C,-1).T @ x.reshape(R*C,-1)
    before = float(np.linalg.norm(residual))
    true_words_w = np.empty_like(w)
    for r in range(R):
        residual += x[r].T@x[r]
        _, true_words_w[r], refit = fit_block(residual,f[r],C)
        x[r].fill(0.)
        x[r,:len(refit)] = refit
        residual -= x[r].T@x[r]
    exact = float(np.linalg.norm(target-x.reshape(R*C,-1).T@x.reshape(R*C,-1)))
    np.testing.assert_allclose(exact,np.linalg.norm(residual),atol=2.e-11,rtol=0.)
    assert exact <= before + 2.e-11
    return (dict(bits=bits,fixed_weight_e2_ha=before,one_sweep_e2_ha=exact),
            dict(words=words.reshape(R,B,-1),bits=bits,tree_edges=e,
                 u=decoded.reshape(R,B,-1),w=true_words_w))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--files", type=Path, nargs="+", required=True)
    parser.add_argument("--bits", type=int, nargs="+", default=[5,6,7,8])
    parser.add_argument("--save", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    target,p,e = read_target(a.source)
    result=[]
    for f in a.files:
        with np.load(f,allow_pickle=False) as z:
            u,w = z["U"].astype(np.float64),z["W"].astype(np.float64)
        u /= np.linalg.norm(u,axis=-1,keepdims=True)
        R,B,C = w.shape
        y=np.einsum("rbc,rbk->rck",w,p.feature(u),optimize=True).reshape(R*C,-1)
        h = float(np.linalg.norm(target-y.T@y))
        row=dict(scope=__doc__, shape=[R,B,C], source=f.parent.name+"/"+f.name,
                 sha256=hashlib.sha256(f.read_bytes()).hexdigest(), continuous_e2_ha=h,
                 rounding=[])
        for b in a.bits:
            m, archive = metrics(target,p,e,u,w,b)
            row["rounding"].append(m)
            if a.save is not None:
                d=a.save / ("r%d-b%d-c%d-p%d.npz"%(R,B,C,b))
                np.savez_compressed(d,**archive)
                m["archive_name"] = d.name
                m["archive_sha256"] = hashlib.sha256(d.read_bytes()).hexdigest()
        result.append(row)
        print(json.dumps(row),flush=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

