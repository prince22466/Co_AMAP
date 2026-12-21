"""Simultaneous all-group widening of the fixed FeMoCo incumbent chart."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from spectral_bank import (
    choose_rows, fit_union, stock_pricing, support_floor, union_floor,
    reconstruct_u_vectors, sha, load_inputs, evaluate_words, read_target, write, sym,
    INTERIM_CAP, FINAL_CAP,
)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("incumbent",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--width",type=int,default=60)
    p.add_argument("--channels",type=int,default=24)
    p.add_argument("--modes",type=int,default=5)
    p.add_argument("--sweeps",type=int,default=10)
    p.add_argument("--bits",type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.s14)
    with np.load(a.incumbent,allow_pickle=False) as d:
        w=d["w"]; words=d["actual"]; precision=int(d["bits"])
        np.testing.assert_array_equal(edges,d["tree_edges"])
    r,b,c=w.shape
    assert a.bits>=precision and a.width>b and a.channels>=c
    words=words<<(a.bits-precision)
    old=words[pair.n:].reshape(r,b,-1)
    decode=lambda x: reconstruct_u_vectors(x/(1<<(a.bits-1)),edges)
    f0=pair.feature(decode(words[pair.n:])).reshape(r,b,-1)
    z=w.transpose(0,2,1)@f0
    x=z.reshape(r*c,-1)
    residual=sym(t-x.T@x)
    ev,V=eigh(residual,subset_by_index=(len(t)-r*a.modes,len(t)-1),check_finite=False)
    assert ev[0]>0
    m,global_modes=ev[::-1],V[:,::-1]
    result=dict(source_sha256=sha(a.s14),input_sha256=sha(a.incumbent),
                  seed_shape=w.shape,new_shape=(r,a.width,a.channels),
                  seed_E2_Ha=float(np.linalg.norm(residual)),bits=a.bits,
                  modes_per_group=a.modes,sweeps=a.sweeps,interim_cap=INTERIM_CAP,
                  final_cap=FINAL_CAP,arms={})
    for method in ("global","coupled"):
        storage=np.empty((r,a.width,len(edges)),dtype=np.int64)
        storage[:,:b]=old
        groups=[]
        for i in range(r):
            if method=="global":
                ix=np.arange(i,r*a.modes,r)
                eig,mode=m[ix],global_modes[:,ix]
            else:
                q=f0[i]
                _,ss,right=np.linalg.svd(q,full_matrices=False)
                core=right[ss>ss[0]*2e-10]
                protrusion=residual@z[i].T
                protrusion-=core.T@(core@protrusion)
                mode,eig,_=np.linalg.svd(protrusion,full_matrices=False)
                eig=eig[:a.modes]
                mode=mode[:,:a.modes]
            sr,frac=choose_rows(pair.unpack(mode.T),eig,mode,edges,pair,a.width-b,a.bits,retained=f0[i])
            storage[i,b:]=sr
            groups.append(dict(retained_rows=b,absolute_mode_coverage=frac))
        actual=np.concatenate((words[:pair.n],storage.reshape(-1,len(edges))),axis=0)
        u=decode(actual[pair.n:]).reshape(r,a.width,pair.n)
        f=pair.feature(u)
        np.testing.assert_array_equal(f[:,:b],f0)
        floor,cov,_=support_floor(t,pair,storage,edges,a.bits)
        uf=union_floor(t,f)
        warm=np.zeros((r,a.width,a.channels))
        warm[:,:b,:c]=w
        pricing=stock_pricing(actual,warm.shape,a.bits)
        print(method,"floor",floor,uf,"price",pricing[0],flush=True)
        ww,trace=fit_union(t,f,warm,a.sweeps)
        obj=load_inputs(dict(U=u,W=ww,H2_I=ww.sum(axis=1),H1_I=np.array(0.),
                             Hsym_lower=np.zeros(pair.n*(pair.n+1)//2)))
        e2=evaluate_words(obj,actual,edges,a.bits)["error_2"]
        np.testing.assert_allclose(e2,trace[-1],atol=2e-8,rtol=0.)
        rank=int(np.linalg.matrix_rank((ww.transpose(0,2,1)@f).reshape(-1,len(t)),tol=1e-8))
        fn=a.out/f"{method}.npz"
        np.savez_compressed(fn,actual=actual,u=u,w=ww,tree_edges=edges,bits=a.bits,words=storage)
        result["arms"][method]=dict(E2_Ha=e2,fit_trace_Ha=trace,archive_sha256=sha(fn),
                symbolic_support_floor_Ha=floor,union_span_floor_Ha=uf,
                packed_pairs_covered_count=cov,fitted_rank=rank,groups=groups,
                resource_prices=pricing)
        write(a.out/"receipt.json",result)
        print(method,"E2",e2,"rank",rank,"fit trace",trace,flush=True)


if __name__=="__main__":
    main()
