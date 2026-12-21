"""Coupled two-group physical retraction with exact b7 lattice acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import norm
from quantized_pursuit import fit_block, quantize, read_target
from teacher_union import global_projection_floor, costs, word_e2
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from joint_quantized import forward, reverse, row_merit

def gram(x):
    k=x.reshape(-1,x.shape[-1]); return k.T@k

def group_obj(x,res):
    x=x.reshape(-1,x.shape[-1])
    return float(norm(x@x.T)**2-2*np.vdot(x@res,x))

def x_from(u,w,pair):
    return w.transpose(0,2,1)@pair.feature(u)

def retraction(orbit,weight,pair,res):
    r,b,n=orbit.shape
    c=weight.shape[2]; k0=r*b*n
    def fg(theta):
        u=theta[:k0].reshape(r,b,n)
        ww=theta[k0:].reshape(r,b,c)
        size=np.linalg.norm(u,axis=2,keepdims=True)
        a=u/size
        ff=pair.feature(a); ch=(ww.transpose(0,2,1)@ff).reshape(r*c,-1)
        yy=ch@ch.T; xr=ch@res
        val=np.vdot(yy,yy)-2*np.vdot(xr,ch)
        jac=(4.*(yy@ch-xr)).reshape(r,c,-1)
        dw=ff@jac.transpose(0,2,1)
        deriv=pair.unpack(ww@jac)
        du=2*np.einsum("...ij,...j->...i",deriv,a,optimize=True)
        du=(du-a*np.sum(a*du,axis=2,keepdims=True))/size
        return float(val), np.concatenate((du.ravel(),dw.ravel()))
    return np.concatenate((orbit.ravel(),weight.ravel())),fg

def pairing(x,res):
    # Score the cross-mass of the current packed channels and coupling
    # along the uncorrected residual, rather than proximity of labels.
    r,c,d=x.shape
    flat=x.reshape(r*c,d)
    arr=[(flat@flat.T).reshape(r,c,r,c),
         ((flat@res)@flat.T).reshape(r,c,r,c)]
    m=[np.sqrt(np.square(k).sum(axis=(1,3))) for k in arr]
    a,b=m
    diag=np.sqrt(np.diag(a))
    a/=diag[:,None]*diag[None,:]
    np.fill_diagonal(a,0.)
    np.fill_diagonal(b,0.)
    scores=(.25*a/max(a.max(),1.e-16)+.75*b/max(b.max(),1.e-16))
    remaining=set(range(r)); order=[]
    while len(remaining)>=2:
        i,j=max(((i,j) for i in remaining for j in remaining if i<j),
                   key=lambda ij:(scores[ij],-ij[0],-ij[1]))
        remaining.remove(i);remaining.remove(j)
        order.append((int(i),int(j)))
    order.extend([(int(j),) for j in sorted(remaining)])
    return order

def fit_local(u,w,res,pair,passes=1):
    w=w.copy(); f=pair.feature(u); x=w.transpose(0,2,1)@f
    d=res-gram(x)
    for k in range(passes):
        for g in range(len(u)) if k%2==0 else reversed(range(len(u))):
            d+=x[g].T@x[g]
            _,nw,z=fit_block(d,f[g],w.shape[2])
            old=group_obj(x[g],d)
            if group_obj(z,d)<old-1.e-12:
                w[g]=nw; x[g].fill(0.); x[g,:len(z)]=z
            d-=x[g].T@x[g]
    return group_obj(x,res),w,x

def lattice(u,w,tables,res,pair,edges,bits,sweeps):
    """Stochastic-free batch of one-bin moves; exact curvature, exact acceptance.

    Compute worst per-row rounding gradients, exact rank-two chemistry change
    for each candidate, then test several widths at the joint exact objective.
    Never accept unless the emitted words strictly reduce the true loss.
    """
    r,b,c=w.shape; m=1<<bits
    arr=tables.reshape(-1,len(edges)).copy()
    current_u=u; current_w=w; trace=[]
    for _ in range(sweeps):
        th=arr*(np.pi/(m//2))
        u,tape=forward(th,edges,pair.n);u=u.reshape(r,b,pair.n)
        f=pair.feature(u); x=w.transpose(0,2,1)@f
        d=gram(x)-res
        gx=(4.*x.reshape(r*c,-1)@d).reshape(r,c,-1)
        gf=w@gx
        h=pair.unpack(gf.reshape(r*b,-1))
        gu=2.*(h@u.reshape(r*b,pair.n)[...,None])[...,0]
        g=reverse(gu,tape,edges)
        selected=np.argsort(np.abs(g),axis=1)[:,-3:]
        rows=np.repeat(np.arange(len(arr)),selected.shape[1])
        cols=selected.ravel()
        dr=-np.sign(g[rows,cols]).astype(np.int64)
        candidate=arr[rows].copy()
        candidate[np.arange(len(rows)),cols]=(candidate[np.arange(len(rows)),cols]+dr)%m
        delta=pair.feature(reconstruct_u_vectors(candidate/(m//2),edges))-f.reshape(r*b,-1)[rows]
        v=(w@x).reshape(r*b,-1); rv=(w@(x.reshape(r*c,-1)@d).reshape(r,c,-1)).reshape(r*b,-1)
        s=np.square(w).sum(axis=2).ravel()
        delta_merit=row_merit(delta,v[rows],rv[rows],s[rows],d)
        kept=[];used=set()
        for j in np.argsort(delta_merit,kind="stable"):
            if delta_merit[j]>=-1.e-11:
                break
            if int(rows[j]) in used:
                continue
            used.add(int(rows[j])); kept.append(j)
        win=group_obj(x,res); best=None; best_k=0
        # Compare nonlinear interaction of weak and strong edits.
        for k in sorted({min(len(kept),j) for j in (1,4,16,32,64,len(kept))}-{0}):
            trial=arr.copy(); jp=np.asarray(kept[:k])
            trial[rows[jp],cols[jp]]=(trial[rows[jp],cols[jp]]+dr[jp])%m
            uu=reconstruct_u_vectors(trial/(m//2),edges).reshape(r,b,pair.n)
            z=x_from(uu,w,pair)
            v1=group_obj(z,res)
            if v1<win-1.e-12:
                best=trial,uu; win=v1; best_k=k
        trace.append(best_k)
        if best is None: break
        arr,current_u=best
        _,current_w,_=fit_local(current_u,w,res,pair,1)
        w=current_w
    xx=x_from(current_u,current_w,pair)
    return group_obj(xx,res),arr.reshape(tables.shape),current_u,current_w,xx,trace

def encode(u,edges,bits):
    shape=u.shape
    q,v=quantize((u/np.linalg.norm(u,axis=-1,keepdims=True)).reshape(-1,shape[-1]),edges,bits)
    return q.reshape(*shape[:2],-1),v.reshape(shape)

def run(target,pair,edges,bits,tab0,u0,w0,blocks,steps,sweeps,method):
    u=u0.copy(); w=w0.copy(); words=tab0[pair.n:].reshape(*w.shape[:2],-1).copy()
    x=x_from(u,w,pair)
    e=target-gram(x)
    trace=[]
    for ix in blocks:
        sel=np.asarray(ix)
        e+=gram(x[sel])
        old=group_obj(x[sel],e)
        pre,numw,numx=fit_local(u[sel],w[sel],e,pair,1)
        best=(pre,words[sel],u[sel],numw,numx,0.,[])
        assert pre<old+1.e-8
        nfev=0; nit=0
        if steps>0:
            s,fg=retraction(u[sel],numw,pair,e)
            z=minimize(fg,s,method="L-BFGS-B",jac=True,
                    options={"maxiter":steps,"maxls":20,"ftol":1.e-13,"gtol":1.e-8})
            nu=z.x[:u[sel].size].reshape(u[sel].shape)
            nu=nu/np.linalg.norm(nu,axis=-1,keepdims=True)
            cw=z.x[u[sel].size:].reshape(numw.shape)
            opts=(1.,) if method in ("single","paired") else (.35,.65,1.,1.25)
            for alpha in opts:
                table,fit=encode(u[sel]+alpha*(nu-u[sel]),edges,bits)
                v1,ww,xx=fit_local(fit,cw if alpha==1. else numw,e,pair,1)
                if v1<best[0]-1.e-12:
                    best=(v1,table,fit,ww,xx,alpha,[])
            nfev=z.nfev; nit=z.nit
        if method=="lattice":
            v1,table,fit,ww,xx,lat=lattice(best[2],best[3],best[1],e,pair,edges,bits,2)
            if v1<best[0]-1.e-12:
                best=(v1,table,fit,ww,xx,best[5],lat)
        loss,tw,uu,ww,xx,alpha,lat=best
        assert loss<=old+1.e-8
        words[sel],u[sel],w[sel],x[sel]=tw,uu,ww,xx
        e-=gram(x[sel])
        rec=dict(groups=list(ix),loss_Ha=float(norm(e)),nfev=int(nfev),nit=int(nit),alpha=alpha,
                 accepted_lattice_widths=lat,block_improvement_sq=old-loss)
        trace.append(rec);print(method,rec,flush=True)
    refits=[]
    for _ in range(sweeps):
        _,w,x=fit_local(u,w,target,pair,1)
        refits.append(float(norm(target-gram(x))))
    actual=np.concatenate((tab0[:pair.n],words.reshape(-1,len(edges))))
    exact=word_e2(w,u,actual,edges,bits)
    np.testing.assert_allclose(exact, refits[-1],atol=2.e-8,rtol=0.)
    return dict(u=u,w=w,bits=np.array(bits),actual=actual,words=words,tree_edges=edges), trace,refits,exact

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=22)
    p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=("single","paired","lattice"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    x=x_from(u,w,pair); residual=t-gram(x)
    first=word_e2(w,u,tab,e,bits); blocks=pairing(x,residual)
    singles=[(g,) for v in blocks for g in v]
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hs(a.seed),s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                steps=a.steps,sweeps=a.sweeps,blocks=blocks,arms={})
    f=a.out/"receipt.json"
    print("Starting",first,blocks,flush=True)
    for arm in a.arms:
        shape=singles if arm in ("frozen","single") else blocks
        arrays,trace,refits,exact=run(t,pair,e,bits,tab,u,w,shape,0 if arm=="frozen" else a.steps,a.sweeps,arm)
        out=a.out/f"{arm}.npz";np.savez_compressed(out,**arrays)
        lo=global_projection_floor(t,pair.feature(arrays["u"]))
        ct=costs(arrays["actual"],w.shape,bits)[:8]
        result["arms"][arm]=dict(E2_Ha=exact,trace=trace,refits=refits,output_sha256=hs(out),bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,exact,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
