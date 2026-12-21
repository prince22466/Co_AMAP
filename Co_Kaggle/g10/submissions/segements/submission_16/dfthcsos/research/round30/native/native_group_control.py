"""Fixed FeMoCo signoff: keep complete native cohorts, retire whole groups only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr
from narrow_native import witness
from quantized_pursuit import read_target
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def choose_cover(coverage, importance, count):
    """Approximate complement via diminishing-return target-mode coverage."""
    missed=np.ones(len(importance))
    keep=[]
    for _ in range(count):
        gain=coverage@(missed*importance)
        gain[keep]=-np.inf
        g=int(np.argmax(gain))
        keep.append(g)
        missed*=1.-coverage[g]
    return np.sort(keep), float(np.dot(1.-missed,importance)/sum(importance))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path)
    p.add_argument("teacher",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    H,pair,_=read_target(a.s14)
    d=dict(np.load(a.teacher,allow_pickle=False))
    r,b,c=38,60,21
    R,B,C=d["W"].shape
    assert (R,B,C)==(65,60,28) and B==b
    n=pair.n
    aw=d["angle_words"]; tree=d["tree_edges"]
    rounded=np.rint(aw/8).astype(np.int64)%128
    u=reconstruct_u_vectors(rounded[n:]/64.,tree).reshape(R,B,n)
    F=pair.feature(u)
    original=pair.feature(d["U"])
    X=d["W"].transpose(0,2,1)@original
    del original
    strength=np.square(X@X.transpose(0,2,1)).sum(axis=(1,2))
    seed=18471
    rng=np.random.default_rng(seed)
    q=qr(H@rng.standard_normal((len(H),192)),mode="economic",check_finite=False)[0]
    ev,V=eigh(q.T@(H@q),check_finite=False)
    dirs=q@V
    importance=np.abs(ev)**.5
    coverage=np.empty((R,len(importance)))
    for g in range(R):
        Q=qr(F[g].T,mode="economic",check_finite=False)[0]
        coverage[g]=np.clip(np.square(Q.T@dirs).sum(axis=0),0.,1.)
    keep,capture=choose_cover(coverage,importance,r)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    rec=dict(target_sha256=sha(a.s14),teacher_sha256=sha(a.teacher),shape=[r,b,c],b7=True,
             target_gate_Ha=.02,cover_sketch_size=len(importance),cover_seed=seed,
             scope="Whole native cohorts only, no row pruning. Fixed-table span witnesses; no refits or score.",
             arms={})
    for tag,groups in (("coverage",keep),("gram_strength",np.sort(np.argsort(-strength,kind="stable")[:r]))):
        o=witness(H,F[groups].reshape(r*b,-1))
        o["native_groups"]=groups.tolist()
        o["surrogate_captured_fraction"]=float(np.dot(1.-np.prod(1.-coverage[groups],axis=0),importance)/sum(importance))
        if tag=="coverage":
            np.testing.assert_allclose(o["surrogate_captured_fraction"],capture,atol=2e-15,rtol=0.)
        rec["arms"][tag]=o
        print(tag,o,flush=True)
        a.out.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
