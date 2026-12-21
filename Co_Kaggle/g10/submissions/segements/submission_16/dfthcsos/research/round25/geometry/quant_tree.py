"""Adaptive Givens chart for weighted finite-precision FeMoCo orbital geometry."""
import argparse,hashlib,heapq,json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from quantized_pursuit import read_target,quantize
from teacher_union import global_projection_floor, costs, word_e2
from coupled_retract import x_from,gram,fit_local,pairing,encode
from deferred_quant import continuous_pass
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

def learn(masses,weights,h,normalize,penalty,depth_penalty):
    """Minimum-cost agglomerative merge under true angular-grid rounding loss.

    Collapsing disjoint subtrees of row-dependent squared norms A,B gives
    angle atan2(sqrt(B),sqrt(A)). A small rounding error rotates an amount
    proportional to A+B. Accumulate that term over all weighted rows.
    """
    n=masses.shape[-1]
    pool={i:(masses[:,i].copy(),i,1,0) for i in range(n)}
    candidates=[]; eps=max(1.e-14,float(np.sum(weights))*1.e-12)
    def distance(x1,x2):
        a,b=(pool[k] for k in (x1,x2)); ma,mb=a[0],b[0];rad=ma+mb
        ratio=np.arctan2(np.sqrt(mb),np.sqrt(ma))/h
        d=ratio-np.rint(ratio)
        err=float(weights@(rad*d*d))
        energy=max(eps,float(weights@rad))
        # Controls are nondimensional. Avoid a pathological deep chain,
        # while permitting sensible unbalanced roots.
        imbalance=np.log2(max(a[2],b[2])/min(a[2],b[2]))
        dep=max(a[3],b[3])+1
        return float(err/energy**normalize*(1.+penalty*imbalance+depth_penalty*dep))
    for j in range(n):
        for i in range(j):
            heapq.heappush(candidates,(distance(i,j),i,j))
    merges=[]
    for nxt in range(n,2*n-1):
        while True:
            val,i,j=heapq.heappop(candidates)
            if i in pool and j in pool: break
        a,ai,an,ad=pool.pop(i)
        b,bi,bn,bd=pool.pop(j)
        # Root coordinate 0 always survives. Otherwise use more weighted
        # active mass as the remaining subtree representative.
        keep=(ai==0 or (bi!=0 and (weights@a)>=(weights@b)))
        p,c=(ai,bi) if keep else (bi,ai)
        merges.append((p,c))
        pool[nxt]=(a+b,p,an+bn,max(ad,bd)+1)
        for k in pool:
            if k!=nxt:
                heapq.heappush(candidates,(distance(k,nxt),k,nxt))
    root=pool[2*n-2]
    assert root[1]==0
    e=np.asarray(merges[::-1],dtype=np.int64)
    visited={0}
    for p,c in e:
        assert int(p) in visited and int(c) not in visited
        visited.add(int(c))
    return e,int(root[3])

def depth(e):
    m={0:0}
    for a,b in e:m[int(b)]=m[int(a)]+1
    return max(m.values())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=22);p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.source,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    n=pair.n;e=d["tree_edges"];bits=int(d["bits"]);h=np.pi/(1<<(bits-1))
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    pairs=pairing(x,t-gram(x))
    block=[(j,) for s in pairs for j in s]
    uu,ww,trace=continuous_pass(t,pair,u.copy(),w.copy(),block,a.steps)
    xx=x_from(uu,ww,pair)
    # This gate-pricing recipe uses actual learned row importance (the
    # square norm of the channel sum that one moving row perturbs).
    sig=np.square(ww@xx).sum(axis=-1).ravel()
    sig=np.sqrt(sig/np.mean(sig)+1.e-8)
    one=reconstruct_u_vectors(tab[:n]/(1<<(bits-1)),e)
    dat=np.vstack((uu.reshape(-1,n),one))
    wt=np.r_[sig,np.full(n,np.mean(sig))]
    arrays=dict(old=e)
    for name,q,bk,dep in (("weighted",.50,.08,.03),("normalized",1.,.12,.08),("shallow",.90,.32,.19)):
        k,l=learn(np.square(dat),wt,h,q,bk,dep)
        arrays[name]=k
    rng=np.random.default_rng(945)
    perm=np.r_[0,rng.permutation(np.arange(1,n))]
    arrays["permuted"]=perm[e]
    hf=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    result=dict(seed_sha256=hf(a.source),s14_sha256=hf(a.s14),scope=__doc__,initial_E2_Ha=first,
                iterations=a.steps,sweeps=a.sweeps,continuous_trace=trace,arms={})
    f=a.out/"receipt.json"
    for label,tree in arrays.items():
        z,v=encode(uu,tree,bits)
        ow,_=quantize(one,tree,bits)
        field=word_e2(ww,v,np.concatenate((ow,z.reshape(-1,len(tree)))),tree,bits)
        flow=[]; w1=ww.copy()
        for _ in range(a.sweeps):
            _,w1,y=fit_local(v,w1,t,pair,1)
            flow.append(float(norm(t-gram(y))))
        tab1=np.concatenate((ow,z.reshape(-1,len(tree))))
        exact=word_e2(w1,v,tab1,tree,bits)
        np.testing.assert_allclose(exact,flow[-1],atol=2.e-8,rtol=0.)
        dot=np.sum(uu*v,axis=-1).ravel()
        weighted_ray=float(np.sqrt((sig@(2.-2.*dot**2))/sig.sum()))
        r=dict(E2_Ha=exact,E2_before_refit_Ha=field,tree_edges=tree.tolist(),maximum_depth=depth(tree),
               weighted_rms_ray_distortion=weighted_ray,refits=flow)
        out=a.out/f"{label}.npz";np.savez_compressed(out,u=v,w=w1,bits=np.array(bits),
                              actual=tab1,words=z,tree_edges=tree)
        r["output_sha256"]=hf(out)
        r["compiler"]=costs(tab1,w.shape,bits)[:8]
        result["arms"][label]=r
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",label,exact,weighted_ray,depth(tree),r["compiler"][0],flush=True)

if __name__=="__main__":
    main()
