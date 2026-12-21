"""Re-encode the same continuously retracted FeMoCo orbitals on new shared trees."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from scipy.optimize import minimize
from quantized_pursuit import read_target, quantize, fit_block
from union_retract import retraction, merit
from teacher_union import global_projection_floor, costs, word_e2

SHA = "2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d"


def fitted_cont(t,pair,u,w,steps):
    xx=w.transpose(0,2,1)@pair.feature(u)
    e=t-xx.reshape(-1,xx.shape[-1]).T@xx.reshape(-1,xx.shape[-1])
    cu,cw=u.copy(),w.copy()
    order=np.argsort(np.linalg.norm(xx@xx.transpose(0,2,1),axis=(1,2)))[::-1]
    result=[]
    for g in order:
        e+=xx[g].T@xx[g]
        win,wr,xr=fit_block(e,pair.feature(cu[g]),w.shape[2])
        if win<merit(xx[g],e)-1e-10:
            wr,xr=cw[g].copy(),xx[g].copy()
        p,fg=retraction(cu[g],wr,pair,e)
        sol=minimize(fg,p,method="L-BFGS-B",jac=True,
                     options={"maxiter":steps,"maxls":20,"ftol":1.e-13,"gtol":1.e-8})
        raw=sol.x[:len(cu[g])*pair.n].reshape(-1,pair.n)
        raw/=np.linalg.norm(raw,axis=1,keepdims=True)
        gain,fit,x=fit_block(e,pair.feature(raw),w.shape[2])
        if gain>merit(xr,e)+1e-12:
            cu[g],cw[g],chosen=raw,fit,x
        else:
            cw[g],chosen=wr,xr
        xx[g].fill(0.); xx[g,:len(chosen)]=chosen
        e-=xx[g].T@xx[g]
        result.append(float(norm(e)))
    return cu,cw,result


def refit(t,pair,v,seed,sweeps):
    f=pair.feature(v); w=seed.copy()
    x=w.transpose(0,2,1)@f
    a=x.reshape(-1,x.shape[-1])
    e=t-a.T@a; seq=[float(norm(e))]
    for k in range(sweeps):
        order=range(len(v)) if k%2==0 else reversed(range(len(v)))
        for g in order:
            e+=x[g].T@x[g]
            val,w1,x1=fit_block(e,f[g],w.shape[2])
            if val>merit(x[g],e)+1.e-12:
                w[g]=w1
                x[g].fill(0.);x[g,:len(x1)]=x1
            e-=x[g].T@x[g]
        seq.append(float(norm(e)))
    return w,seq


def order_graph(children, anchor, policy):
    """Emit any edge DFS or priority-topological order from true rooted tree."""
    ready=[(0,j) for j in children[0]]
    out=[]
    while ready:
        p,c=next(iter(ready)) if policy=="dfs" else max(ready,key=lambda edge:anchor[edge[1]])
        ready.remove((p,c));out.append((p,c))
        if policy=="dfs":
            ready=[(c,j) for j in children[c]]+ready
        else:
            ready.extend((c,j) for j in children[c])
    assert len(out)==len(children)-1
    return np.asarray(out,dtype=np.int64)


def candidate_trees(edge, u, w, one, seed):
    n=u.shape[-1]
    children=[[] for _ in range(n)]
    for p,c in edge:children[p].append(c)
    strength=np.linalg.norm(w,axis=2).ravel()
    f=u.reshape(-1,n)**2
    m=strength**2@f; m/=m.sum()
    ow=np.ones(len(one))/len(one)
    mo=ow@(one**2)
    result=dict(original=edge)
    rng=np.random.default_rng(seed)
    for name,p in (("mass-desc",m),("mass-asc",-m),("onebody",mo),("balanced",m+.5*mo)):
        ch=[sorted(g,key=lambda j:-p[j]) for g in children]
        result["sibling-"+name]=order_graph(ch,p,"dfs")
    for k in range(8):
        ch=[rng.permutation(g).tolist() for g in children]
        result[f"sibling-control-{k}"]=order_graph(ch,m,"dfs")
    # Cross physical coordinate grouping; capped branching and depth.
    Z=np.vstack((f*strength[:,None]/norm(strength),.35*one**2/np.sqrt(n)))
    Gram=Z.T@Z
    features=Gram/np.sqrt(np.outer(np.diag(Gram),np.diag(Gram))).clip(1.e-20)
    for cap,mode in ((2,1),(3,1),(4,1),(4,0),(6,1),(6,-1)):
        mask=np.zeros(n,dtype=bool);mask[0]=True
        degree=np.zeros(n,dtype=int);depth=np.zeros(n,dtype=int)
        ch=[[] for _ in range(n)]
        for _ in range(1,n):
            score=mode*features-.12*depth[:,None]+.75*np.sqrt(m)[None,:]
            score[~mask]=-np.inf;score[degree>=cap]=-np.inf;score[:,mask]=-np.inf
            p,c=np.unravel_index(int(np.argmax(score)),score.shape)
            assert np.isfinite(score[p,c])
            mask[c]=True;degree[p]+=1;depth[c]=depth[p]+1;ch[p].append(c)
        result[f"tree-degree-{cap}-cluster-{mode}"]=order_graph(ch,m,"breadth")
    result["star-mass-desc"]=np.asarray([(0,j) for j in np.argsort(-m) if j])
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("s14",type=Path);ap.add_argument("seed",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--steps",type=int,default=18);ap.add_argument("--sweeps",type=int,default=3)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    one=reconstruct_u_vectors(d["angle_words"][:n]/(1<<(bits-1)),edges)
    cu,cw,trace=fitted_cont(t,pair,u,w,a.steps)
    print("shared continuous E2",trace[-1],flush=True)
    fx=cu.reshape(-1,n)
    rows=[]
    for label,tree in candidate_trees(edges,cu,cw,one,20261221).items():
        one_words,_=quantize(one,tree,bits)
        ww,uq=quantize(fx,tree,bits);uq=uq.reshape(u.shape)
        ff=pair.feature(uq)
        z=(cw.transpose(0,2,1)@ff).reshape(-1,len(t))
        direct=float(norm(t-z.T@z))
        print("screen",label,direct,flush=True)
        rows.append((direct,label,tree,ww,uq,one_words))
    rows.sort(key=lambda col:(col[0],col[1]))
    shortlist=rows[:3]
    if "original" not in [item[1] for item in shortlist]:
        shortlist.append(next(item for item in rows if item[1]=="original"))
    result=[]
    for e0,label,tree,words,uq,one_words in shortlist:
        wc,fit=refit(t,pair,uq,cw,a.sweeps)
        allwords=np.concatenate((one_words,words))
        e2=word_e2(wc,uq,allwords,tree,bits)
        assert abs(e2-fit[-1])<2.e-8
        price=costs(allwords,wc.shape,bits)[0]
        lo=global_projection_floor(t,pair.feature(uq))
        out=a.out/f"{label}.npz"
        np.savez_compressed(out,u=uq,w=wc,tree_edges=tree,bits=bits,actual=allwords,
                            words=words.reshape(*u.shape[:2],-1))
        res=dict(label=label,shape=list(wc.shape),best_stock_price=price,resources=[price],
                 E2_exact_Ha=e2,direct_before_refits_Ha=e0,E2_trace=fit,
                 fixed_global_span_floor_Ha=lo,archive_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        result.append(res)
        print("fit",res,flush=True)
    out=dict(archive_sha256=SHA,source_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),
             continuous_trace=trace,screen=[dict(label=k,e2_Ha=v) for v,k,*_ in rows],
             arms={x["label"]:x for x in result})
    (a.out/"receipt.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
