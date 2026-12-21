"""Fixed FeMoCo: bound span expansion when incumbent orbital features are kept."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, eigvalsh, qr
from quantized_pursuit import read_target
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

def frontier(t,a,budget,gate):
    # Keeping extra QR columns even in rank-deficient cases favors relaxation.
    q=qr(a,mode="economic",check_finite=False)[0]
    tq=t@q
    m=q.T@tq
    exact2=np.vdot(t,t)-np.vdot(m,m)
    # P T is the part of the target unreachable by a span-Q matrix
    # when P projects off Q. New k directions can make a rank-k correction
    # to this part at most. Compute singular squares without an SVD.
    pt=t-q@tq.T
    squares=np.maximum(eigvalsh(pt@pt.T,check_finite=False)[::-1],0)
    # An explicit unconstrained witness: append the largest eigenvectors
    # of the residual covariance, then refit the *whole* enlarged span.
    eig,u=eigh(pt@pt.T,subset_by_index=(len(t)-budget,len(t)-1),check_finite=False)
    u=qr(u[:,::-1]-q@(q.T@u[:,::-1]),mode="economic",check_finite=False)[0]
    ut=t@u
    uu=u.T@ut
    qu=q.T@ut
    v=[]
    for k in sorted({0,1,8,16,24,32,48,64,96,128,budget} & set(range(budget+1))):
        tail=float(np.sqrt(np.sum(squares[k:])))
        witness=float(np.sqrt(max(0.,exact2-2*np.vdot(qu[:,:k],qu[:,:k])-np.vdot(uu[:k,:k],uu[:k,:k]))))
        assert tail<=witness+2e-6
        v.append(dict(added_pair_directions=k,lower_e2_ha=tail,witness_e2_ha=witness))
    tails=np.sqrt(np.r_[np.cumsum(squares[::-1])[::-1],0])
    lower_k=int(np.flatnonzero(tails<=gate)[0])
    return dict(tail_at_threshold_ha=float(tails[lower_k]),tail_before_threshold_ha=float(tails[lower_k-1]) if lower_k else None,start_floor_ha=float(np.sqrt(exact2)),relaxed_incumbent_dim=q.shape[1],
        no_append_fewer_than=lower_k,gate_ha=gate,frontier=v)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("archives",type=Path,nargs="+");p.add_argument("--dimension",type=int,default=200)
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    out={}
    for path in a.archives:
        with np.load(path,allow_pickle=False) as d:
            n=pair.n
            us=reconstruct_u_vectors(d["actual"][n:]/(1<<(int(d["bits"])-1)),edges)
        f=frontier(t,pair.feature(us).T,a.dimension,.020)
        f["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        out[path.parent.name if path.name=="diagnostic.npz" else path.stem]=f
        a.out.write_text(json.dumps(out,indent=2)+"\n")
        print(path.name,f,flush=True)
