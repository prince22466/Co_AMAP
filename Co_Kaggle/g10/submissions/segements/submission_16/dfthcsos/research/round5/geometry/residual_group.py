"""Fixed FeMoCo group initialization by exact residual coupling on a word pool."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import fit_block, make_starts, quantize, read_target


def positive_energy(matrix, cap):
    lam=np.linalg.eigvalsh(matrix)[-cap:]
    return np.square(np.maximum(lam,0)).sum()


def choose_atoms(gram,res_proj,width,cap,mode,beam):
    """Residual Gram G and K are over pool atoms orthogonalized against Q.

    C[i,k] = <f_i^perp, R q_k>. B[k,l] = <q_k,R q_l>.
    When adding q, B extends by a projected cross vector and new QR row.
    """
    g=gram.copy()
    k=res_proj.copy()
    n=len(g)
    x=np.zeros((n,0))
    h=np.zeros((0,0))
    selected=[]
    for step in range(width):
        norm2=np.diag(g)
        active=np.flatnonzero(norm2>2e-8)
        if len(active)==0:
            raise ArithmeticError("Pool lacks independent orbital atoms")
        z=np.diag(k)[active]/norm2[active]
        y=x[active]/np.sqrt(norm2[active,None])
        if mode=="trace":
            ix=active[int(np.argmax(z))]
        else:
            # Cheap exact signed Frobenius increment ranks an inner beam.
            priority=np.square(z)+2*np.square(y).sum(axis=1)
            top=np.argsort(-priority,kind="stable")[:beam].tolist()
            top.append(int(np.argmax(z))) # trace proposal considered too
            def objective(index):
                p=np.empty((step+1,step+1))
                p[:step,:step]=h
                p[step,:step]=p[:step,step]=y[index]
                p[step,step]=z[index]
                return positive_energy(p,cap)
            pick=max(dict.fromkeys(top),key=objective)
            ix=active[pick]
        norm=np.sqrt(norm2[ix])
        a=g[:,ix]/norm
        t=k[:,ix]/norm
        cross=x[ix]/norm
        self_r=k[ix,ix]/norm2[ix]
        h=np.pad(h,((0,1),(0,1)))
        h[-1,:-1]=h[:-1,-1]=cross
        h[-1,-1]=self_r
        x=np.column_stack((x,t))-a[:,None]*h[-1,:]
        k-=a[:,None]*t[None,:]+t[:,None]*a[None,:]-self_r*a[:,None]*a[None,:]
        g-=a[:,None]*a[None,:]
        g[ix,:]=0
        g[:,ix]=0
        selected.append(ix)
    return np.asarray(selected),float(positive_energy(h,cap))


def pool_select(residual,pair,edges,bits,specs,width,cap,mode,beam):
    w,u=quantize(np.concatenate([v for _,v in specs]),edges,bits)
    _,keep=np.unique(w,axis=0,return_index=True)
    order=np.sort(keep)
    w,u=w[order],u[order]
    f=pair.feature(u)
    g=f@f.T
    k=(f@residual)@f.T
    k=(k+k.T)*.5
    i,score=choose_atoms(g,k,width,cap,mode,beam)
    actual=fit_block(residual,f[i],cap)
    np.testing.assert_allclose(score,actual[0],rtol=3e-7,atol=2e-8)
    return w[i],u[i],actual


def solve(t,pair,edges,shape,bits,mode,nsweeps,seed,beam):
    r,b,c=shape
    residual=t.copy()
    groups=[]
    trace=[]
    rng=np.random.default_rng(seed)
    for sweep in range(nsweeps):
        for gr in range(r):
            prev=groups[gr] if gr<len(groups) else None
            if prev is not None:
                residual+=prev[-1].T@prev[-1]
            specs=list(make_starts(residual,pair,b,rng,6,diagcross=True))
            candidates=[]
            for name,new in specs:
                words,u=quantize(new,edges,bits)
                gain,w,x=fit_block(residual,pair.feature(u),c)
                candidates.append((name,gain,words,u,w,x))
            if mode != "base":
                words,u,data=pool_select(residual,pair,edges,bits,specs,b,c,mode,beam)
                gain,w,x=data
                candidates.append((mode,gain,words,u,w,x))
            if prev is not None:
                gain,w,x=fit_block(residual,pair.feature(prev[3]),c)
                candidates.append(("unchanged_words",gain,prev[2],prev[3],w,x))
            name,gain,words,u,w,x=sel=max(candidates,key=lambda row:row[1])
            if prev is None:
                groups.append(sel)
            else:
                groups[gr]=sel
            residual-=x.T@x
            step={"sweep":sweep,"group":gr,"choice":name,"e2_ha":float(np.linalg.norm(residual)),
                  "gains":{row[0]:row[1] for row in candidates}}
            trace.append(step)
            print(json.dumps({"bits":bits,"mode":mode,**step}),flush=True)
    w=np.stack([g[4] for g in groups])
    u=np.stack([g[3] for g in groups])
    words=np.stack([g[2] for g in groups])
    x=np.concatenate([g[-1] for g in groups])
    e2=float(np.linalg.norm(t-x.T@x))
    np.testing.assert_allclose(e2,trace[-1]["e2_ha"],rtol=0,atol=2e-12)
    return words,u,w,e2,trace


def selftest():
    rr=np.array([[4.,0,2],[0,3,0],[2,0,2]])
    trace,tg=choose_atoms(np.eye(3),rr,2,2,"trace",3)
    coup,cg=choose_atoms(np.eye(3),rr,2,2,"coupling",3)
    np.testing.assert_array_equal(trace,[0,1])
    np.testing.assert_array_equal(coup,[0,2])
    np.testing.assert_allclose([tg,cg],[25,28])
    rng=np.random.default_rng(42)
    f=rng.standard_normal((20,12))
    rr=rng.standard_normal((12,12))
    rr=(rr+rr.T)/2
    for mode in ("trace","coupling"):
        ids,gain=choose_atoms(f@f.T,(f@rr)@f.T,8,5,mode,8)
        np.testing.assert_allclose(gain,fit_block(rr,f[ids],5)[0],atol=1e-10)
    print("PASS: known nonzero cross term and exact projected-gain reconstruction",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--shape",type=int,nargs=3,default=[24,25,18])
    p.add_argument("--bits",type=int,default=6)
    p.add_argument("--seed",type=int,default=839)
    p.add_argument("--beam",type=int,default=8)
    p.add_argument("--sweeps",type=int,default=1)
    p.add_argument("--modes",nargs="+",default=["base","trace","coupling"],choices=["base","trace","coupling"])
    p.add_argument("--selftest",action="store_true")
    a=p.parse_args()
    if a.selftest:
        selftest()
        if a.out is None:
            return
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,edges=read_target(a.source)
    result=[]
    for mode in a.modes:
        words,u,w,e2,trace=solve(t,pair,edges,a.shape,a.bits,mode,a.sweeps,a.seed,a.beam)
        path=a.out/f"{mode}.npz"
        np.savez_compressed(path,u=u,w=w,bits=a.bits,words=words,tree_edges=edges)
        labels={}
        for rec in trace:
            name=rec["choice"]
            labels[name]=labels.get(name,0)+1
        result.append({"scope":"FeMoCo exact two-body word diagnostic; not a full score.",
                       "shape":a.shape,"bits":a.bits,"mode":mode,"seed":a.seed,
                       "sweeps":a.sweeps,"beam":a.beam,"e2_ha":e2,"accepted_labels":labels,
                       "checkpoint":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                       "trace":trace})
        (a.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({k:v for k,v in result[-1].items() if k!="trace"}),flush=True)

if __name__=="__main__":
    main()
