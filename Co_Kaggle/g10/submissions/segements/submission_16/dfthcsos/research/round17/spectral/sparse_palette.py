"""Fresh sparse orbital pursuit for the fixed FeMoCo molecular target."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.sparse.linalg import eigsh
from quantized_pursuit import read_target, quantize, fit_block
from unlock_sixth import bill, official, sha

def palette(pair, arm):
    """Return atoms with at most two nonzero components, and sparse metadata."""
    lookup = np.zeros((pair.n,pair.n),int)
    lookup[pair.i,pair.j] = np.arange(len(pair.i))
    diag = lookup.diagonal()
    off = np.flatnonzero(pair.i != pair.j)
    turns = {"plus":(8,), "signed":(8,-8),
             "asymmetric":(8,-8,4,-4,12,-12)}[arm]
    i = np.r_[np.arange(pair.n), np.tile(pair.i[off],len(turns))]
    j = np.r_[np.arange(pair.n), np.tile(pair.j[off],len(turns))]
    ang = np.r_[np.zeros(pair.n),np.repeat(turns,len(off))]*np.pi/32
    ca, sa = np.cos(ang),np.sin(ang)
    a = np.zeros((len(i),pair.n)); r = np.arange(len(i))
    a[r,i] = ca
    a[r[pair.n:],j[pair.n:]] = sa[pair.n:]
    return a, (i,j,ca,sa,diag[i],diag[j],lookup[i,j])

def leverage(vectors, vals, meta):
    _,_,a,b,di,dj,off = meta
    return (np.square(a)[:,None]*vectors[di]+np.square(b)[:,None]*vectors[dj]
            + (np.sqrt(2)*a*b)[:,None]*vectors[off])*np.sqrt(np.maximum(vals,0.))

def choose(y, u, meta, width, floor, objective="trace"):
    # Pivoted Gram-Schmidt in the physical packed-pair metric;
    # candidate cross-products are exactly (u_i dot u_j)^2.
    i,j,a,b,*_=meta
    q=np.zeros((len(u),width))
    norm=np.ones(len(u))
    y=y.copy()
    selected=[]
    z=np.empty((width,y.shape[1]))
    for k in range(width):
        den=np.maximum(norm,1e-10)
        g=np.square(y).sum(axis=1)/den
        if objective=="frobenius":
            g=np.square(g)+2*np.square(y@z[:k].T).sum(axis=1)/den
        g[norm<=floor]=-np.inf
        pick=int(np.argmax(g)); assert np.isfinite(g[pick])
        selected.append(pick)
        cross=np.square(a*u[pick,i]+b*u[pick,j])
        if k:
            cross-=q[:,:k]@q[pick,:k]
        current=cross/np.sqrt(norm[pick])
        q[:,k]=current
        z[k]=y[pick]/np.sqrt(norm[pick])
        if objective=="trace":
            y-=current[:,None]*y[pick]/np.sqrt(norm[pick])
        else:
            y-=current[:,None]*z[k]
        norm-=current*current
    return np.array(selected)

def optimize(target,pair,edges,a):
    u,meta=palette(pair,a.arm)
    rng=np.random.default_rng(815)
    r,b,c=a.groups,a.width,a.channels
    res=target.copy()
    # Deterministic matched starting vectors even if the residuals diverge.
    initial=rng.standard_normal((a.passes,r,len(target)))
    blocks=[]; trace=[]
    for sweep in range(a.passes):
        for g in (range(r) if sweep%2==0 else reversed(range(r))):
            prior=blocks[g] if sweep else None
            if prior is not None:
                res+=prior[3].T@prior[3]
            val,vec=eigsh(res,k=a.modes,which="LA",v0=initial[sweep,g],
                          tol=8e-6,maxiter=300)
            y=leverage(vec,val,meta)
            selected=choose(y,u,meta,b,a.pivot_floor,a.objective)
            words,decoded=quantize(u[selected],edges,6)
            # All palette atoms are exactly representable in a b6 tree.
            np.testing.assert_allclose(decoded,u[selected],atol=5e-14,rtol=0.)
            gain,w,x=fit_block(res,pair.feature(decoded),c)
            changed=True
            if prior is not None:
                alt,wp,xp=fit_block(res,pair.feature(prior[1]),c)
                if alt>=gain:
                    words,decoded,w,x=prior[0],prior[1],wp,xp
                    changed=False
            row=(words,decoded,w,x,int(np.linalg.matrix_rank(x,tol=1e-10)))
            if prior is None: blocks.append(row)
            else: blocks[g]=row
            res-=x.T@x
            trace.append(dict(sweep=sweep+1,group=g,changed=changed,error_2_ha=float(np.linalg.norm(res))))
            print(a.arm,trace[-1],flush=True)
    words,us,w=map(np.stack,zip(*[q[:3] for q in blocks]))
    return words,us,w,trace,len(u),sum(q[4] for q in blocks)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--incumbent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=('plus','signed','asymmetric'),required=True)
    p.add_argument('--groups',type=int,default=27);p.add_argument('--width',type=int,default=23)
    p.add_argument('--channels',type=int,default=12);p.add_argument('--passes',type=int,default=2)
    p.add_argument('--modes',type=int,default=8);p.add_argument('--pivot-floor',type=float,default=0.005)
    p.add_argument("--objective",choices=("trace","frobenius"),default="trace")
    a=p.parse_args()
    t,pair,edges=read_target(a.source)
    words,us,w,trace,arms,channels=optimize(t,pair,edges,a)
    with np.load(a.incumbent,allow_pickle=False) as dat:
        one=dat["actual"][:pair.n]
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    records=[]; arrays={}; r,b,c=w.shape
    for order in ["given","lex","rlex"]:
        ids=[np.lexsort(tuple((z if order=="lex" else -z).T[::-1]))
             if order!="given" else np.arange(b) for z in words]
        ids=np.array(ids)
        s=np.arange(r)[:,None]
        ww,uu,v=words[s,ids],us[s,ids],w[s,ids]
        actual=np.concatenate((one,ww.reshape(r*b,-1)))
        records.extend(dict(row_order=order,**l) for l in bill(actual,(r,b,c)))
        arrays[order]=(actual,ww,uu,v)
    win=min(records,key=lambda q:q["proxy_lambda52"])
    actual,words,us,w=arrays[win["row_order"]]
    e2,v=official(actual,w,pair,edges,b)
    np.testing.assert_allclose(e2,trace[-1]["error_2_ha"],atol=3e-9,rtol=0.)
    np.testing.assert_allclose(v,us,atol=5e-14,rtol=0.)
    f=pair.feature(us).reshape(r*b,-1)
    ns=np.linalg.svd(f,compute_uv=False)
    rank=int(np.count_nonzero(ns>ns[0]*2e-10))
    a.out.mkdir(exist_ok=True,parents=True)
    dst=a.out/f"{a.arm}.npz"
    np.savez_compressed(dst,bits=6,actual=actual,words=words,tree_edges=edges,w=w,u=us)
    rec=dict(scope="fixed FeMoCo molecular E2 and exact lookup resource scenario only",
             source_sha256=sha(a.source),fixed_one_body_from_sha256=sha(a.incumbent),
             archive_sha256=sha(dst),shape=w.shape,arm=a.arm,candidate_atoms=arms,
             modes=a.modes,pivot_floor=a.pivot_floor,objective=a.objective,trace=trace,actual_e2_ha=e2,
             orbital_pair_feature_rank=rank,stored_channels=channels,
             atlas_at_lambda52=records,best_resource_scenario=win)
    (a.out/f"{a.arm}.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Final",a.arm,e2,rank,channels,win,flush=True)
if __name__=="__main__":main()
