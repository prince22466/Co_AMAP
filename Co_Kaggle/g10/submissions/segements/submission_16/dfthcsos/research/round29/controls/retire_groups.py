"""Reshape a fixed FeMoCo dictionary by retiring and redistributing cohorts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr, norm
from scipy.optimize import linear_sum_assignment
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from channel_frontier import refit
from oriented_pages import plan

def route(F,M,core,retired,cap):
    r=len(core)
    d=F[retired].reshape(-1,F.shape[-1]); Q=[qr(F[i].T,mode="economic",check_finite=False)[0] for i in core]
    external=d@M
    A=np.empty((len(d),r))
    for j,q in enumerate(Q):
        z=d@q
        x=external@q
        A[:,j]=np.sum(x*x,axis=1)+.10*np.sum(external*external,axis=1)*np.sum(z*z,axis=1)
    ids,slots=linear_sum_assignment(-np.repeat(A,cap,axis=1))
    out=[ids[slots//cap==j].tolist() for j in range(r)]
    unused=list(set(range(len(d)))-set(sum(out,[])))
    assert not unused
    return out, A

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("arc",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--sweeps",type=int,default=5)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    d=np.load(a.arc,allow_pickle=False)
    w=d["w"];R,B,C=w.shape
    assert (R,B,C)==(33,69,24)
    H,pair,_=read_target(a.s14)
    n=pair.n; tree=d["tree_edges"]; bits=int(d["bits"]);table=d["actual"]
    u=reconstruct_u_vectors(table[n:]/(1<<(bits-1)),tree).reshape(R,B,n)
    np.testing.assert_allclose(u,d["u"],rtol=0.,atol=5.e-14)
    F=pair.feature(u); X=w.transpose(0,2,1)@F
    z=X.reshape(R*C,-1)
    res=H-z.T@z
    cost=np.sum(np.square(X@X.transpose(0,2,1)),axis=(1,2))
    retired=np.argsort(cost,kind="stable")[:3]
    kept=np.array([i for i in range(R) if i not in retired])
    slot=7;newB=B+slot;newC=26
    idx,A=route(F,res,kept,retired,slot)
    rng=np.random.default_rng(8145)
    order=rng.permutation(len(retired)*B)
    random=[order[i*slot:(i+1)*slot].tolist() for i in range(len(kept))]
    # There are 207 old rows and 210 slots. Fill the three empty slots
    # with a duplicate from each receiving group, unused by restriction.
    ar=np.arange(R*B).reshape(R,B)
    gone=ar[retired].ravel()
    info={}
    for tag,group in (("current",None),("random",random),("coupling",idx)):
        if group is None:
            ff=F;neww=w;tu=u;ww=table;nc=C
            shp=list(w.shape);capture=None
        else:
            ids=[np.r_[ar[g],gone[ind],np.repeat(ar[g][0],slot-len(ind))] for g,ind in zip(kept,group)]
            capture=float(sum(A[ii,j].sum() for j,ii in enumerate(group)))
            ids=np.array(ids)
            ff=F.reshape(-1,len(H))[ids]
            tu=u.reshape(-1,n)[ids]
            neww=np.zeros((len(kept),newB,newC));neww[:,:B,:C]=w[kept]
            ww=np.concatenate((table[:n],table[n:][ids.ravel()]))
            nc=newC;shp=list(neww.shape)
        cs,coef=refit(H,ff,neww,[nc],a.sweeps,return_weights=True)
        W=coef[nc]
        opt=cs[nc]["E2_trace_Ha"][-1]
        tape=plan(ww,bits,shp)
        df=a.out/f"{tag}.npz"
        np.savez_compressed(df,u=tu,w=W,bits=bits,tree_edges=tree,
                            words=ww[n:].reshape(shp[0],shp[1],-1),actual=ww)
        info[tag]=dict(shape=shp,E2_Ha=opt,trace=cs[nc]["E2_trace_Ha"],price={k:v for k,v in tape.items() if k!="batches"},
                       affinity_capture=capture,archive_sha256=sha(df))
        print(tag,info[tag],flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=sha(a.arc),S14_sha256=sha(a.s14),retired=retired.tolist(),
            cost_by_parent_group=cost.tolist(),arms=info,sweeps=a.sweeps,
            scope="Fixed actual R28/R29 physical angle rays, exact E2 fit and static lookup pricing. Not a complete score."),
            indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
