"""Variable projection on active physical FeMoCo ray cohorts, then exact quantization."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from scipy.optimize import minimize
from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, word_e2
from donor_reallocation import refit

PIN="dc80c343626015c3c8df671f9586ae94f42da91ca97d2ffc352b050b635974e5"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def active_value_grad(u,pair,M,c,active):
    F=pair.feature(u)
    # The envelope derivative holds the optimal grouped weights fixed.
    # X is the represented factor matrix in the packed molecular basis.
    val,w,x=fit_block(M,F,c)
    residual_act=x@M-(x@x.T)@x
    gz=-8.*np.einsum("brq,bq->br",pair.unpack(w[active,:len(x)]@residual_act),
                     u[active],optimize=True)
    return -val,gz,w,x

def tangent(u,z):
    return z-np.einsum("bd,bd->b",u,z)[:,None]*u

def retraction(uc,z):
    s=tangent(uc,z)
    q=uc+s
    d=np.linalg.norm(q,axis=1)
    return q/d[:,None],d

def score_rounding(d,a,b,rb,rho):
    """Upper bound on exact one-row error change at fixed channel coefficients."""
    ds=np.einsum("nd,nd->n",d,d)
    db=np.einsum("nd,nd->n",d,b)
    bs=np.einsum("nd,nd->n",b,b)
    first=-4.*np.einsum("nd,nd->n",d,rb)
    bound=first+2.*a*rho*ds+2.*bs*ds+2.*db**2+4.*a*ds*db+a**2*ds**2
    return bound,first


def rounding_merit(M,d,w,x):
    """Fast exact fixed-weight loss change for subsets of quantized ray moves."""
    S=x@x.T
    Hd=(d@M)@d.T
    Dx=d@x.T
    Dh=d@(M@x.T)
    DD=d@d.T
    base=np.sum(S*S)
    def score(arr):
        a=np.asarray(arr,dtype=int)
        W=w[a]
        C=W.T@Dx[a]
        A=S+C+C.T+W.T@DD[np.ix_(a,a)]@W
        v=2.*float(np.vdot(W,Dh[a]))+float(np.vdot(W,Hd[np.ix_(a,a)]@W))
        return float(np.sum(A*A)-base-2.*v)
    return score


def exact_mask(M,old,proposal,w,x,pair):
    d=pair.feature(proposal)-pair.feature(old)
    ready=np.flatnonzero(np.linalg.norm(d,axis=1)>1.e-10).tolist()
    score=rounding_merit(M,d,w,x)
    seq=[];best=0.; stops=[]
    while ready:
        val,j=min((score(seq+[j]),j) for j in ready)
        if val>=best-1.e-13:
            if len(ready)<2:break
            # Single-move proxy orders an exact pair fallback.
            single=sorted(ready,key=lambda i:score(seq+[i]))[:6]
            pairval,ii,jj=min((score(seq+[u,v]),u,v) for k,u in enumerate(single) for v in single[k+1:])
            if pairval>=best-1.e-13:break
            for z in (ii,jj):seq.append(z);ready.remove(z)
            best=pairval
        else:
            seq.append(j);ready.remove(j);best=val
        if len(seq)>=3 and len(stops)<3:
            stops.append(seq.copy())
    if seq:stops.append(seq)
    return stops,best


def improve(u,w,words,pair,M,edges,bits,rows,steps,arm,radius):
    c=w.shape[-1]
    allids=np.arange(len(u))
    base,grad,w0,x0=active_value_grad(u,pair,M,c,allids)
    if arm=="frozen":
        return u,w0,x0,words,dict(rows_moved=0,proposals=0,optimizer_iterations=0,
                    exact_capture_gain_sq=0.,choice="frozen")
    g_t=tangent(u,grad)
    magnitude=np.linalg.norm(g_t,axis=1)
    scale_w=np.linalg.norm(w0,axis=1)
    # Most moves go to rows with the strongest projected derivative. Low
    # leverage, nonzero rows compete by gradient per unit of channel mass.
    active_min=max(1,int(rows*.7));active_max=min(rows,len(u))
    common=list(np.argsort(-magnitude,kind="stable")[:active_min])
    for j in np.argsort(-magnitude/np.maximum(np.sqrt(scale_w),.14),kind="stable"):
        if int(j) not in common:common.append(int(j))
        if len(common)>=active_max:break
    j=np.asarray(common,dtype=int)
    anchor=u[j]
    gref=np.median(magnitude[j][magnitude[j]>1.e-12]) if np.any(magnitude[j]>1.e-12) else 1.
    scale=np.clip((gref/np.maximum(magnitude[j],1.e-12))**.35,.35,2.4)[:,None]
    rg=1.5e-4*np.maximum(scale_w[j],.03)
    # Penalize excursions beyond a permissive physical-trust radius; this
    # is proposal-only and never enters exact candidate acceptance.
    def value(x):
        z=x.reshape(anchor.shape)*scale
        q,den=retraction(anchor,z)
        up=u.copy();up[j]=q
        val,g,w,x0=active_value_grad(up,pair,M,c,j)
        g=tangent(anchor,tangent(q,g)/den[:,None])
        d=tangent(anchor,z)
        sz=np.linalg.norm(d,axis=1)
        h=np.maximum(0.,sz-radius)
        pt=rg*sz**2+1.e-3*h**2
        g+=(2.*rg+2.e-3*h/np.maximum(sz,1.e-14))[:,None]*d
        return float(val-base+pt.sum()),(g*scale).ravel()
    oo=minimize(value,np.zeros(anchor.size),jac=True,method="L-BFGS-B",
                options=dict(maxiter=steps,ftol=1.e-12,gtol=1.e-9,maxls=15))
    z=oo.x.reshape(anchor.shape)*scale
    va=u.copy()
    best=(base,u,w0,x0,words);choice="unchanged"; evaluations=0; seen=set()
    lines=[(str(x),x) for x in (.25,.4,.6,.77,.9,1.,1.14,1.3,1.5)]
    # Compare two mixed retractions of the large and small physical movers.
    dn=np.linalg.norm(tangent(anchor,z),axis=1)
    hi=dn>=np.median(dn)
    for x,y in ((.65,1.15),(.85,1.35),(1.2,.7),(1.,.4)):
        lines.append((f"split-{x}-{y}",np.where(hi,x,y)[:,None]))
    if arm=="projective-round":
        R=M-x0.T@x0
        wa=w0[j,:len(x0)]
        xb=wa@x0
        bR=xb@R
        av=np.linalg.norm(wa,axis=1)**2
        oldF=pair.feature(anchor)
        min_bound=np.full(len(j),np.inf); min_linear=min_bound.copy()
        pB=anchor.copy();pL=anchor.copy();wB=words[j].copy();wL=wB.copy()
    for tag,a in lines:
        cand,_=retraction(anchor,z*a)
        v,uu=quantize(cand,edges,bits)
        pool=words.copy();pool[j]=v
        # Force identity rows to keep their exact previous representation.
        alias=np.max(np.abs(uu-anchor),axis=1)<1.e-13
        pool[j[alias]]=words[j[alias]]
        tok=pool.tobytes()
        if tok in seen or np.array_equal(pool,words):continue
        seen.add(tok)
        if arm=="projective-round":
            ds=pair.feature(uu)-oldF
            ub,dt=score_rounding(ds,av,xb,bR,float(norm(R)))
            better=ub<min_bound
            pB[better]=uu[better];wB[better]=v[better];min_bound[better]=ub[better]
            better=dt<min_linear
            pL[better]=uu[better];wL[better]=v[better];min_linear[better]=dt[better]
        va[j]=uu;va[j[alias]]=anchor[alias]
        before,wc,xc=fit_block(M,pair.feature(va),c);evaluations+=1
        score=-before
        if score<best[0]-1.e-12:
            best=score,va.copy(),wc,xc,pool
            choice=tag
    if arm=="projective-round" and evaluations:
        gains=[]
        for tag,p0,w1 in (("merit-bound",pB,wB),("tangent-linear",pL,wL)):
            masks,exact=exact_mask(M,anchor,p0,wa,x0,pair)
            gains.append(exact)
            for mask in masks:
                jj=j[mask]
                pool=words.copy();pool[jj]=w1[mask]
                tok=pool.tobytes()
                if tok in seen or np.array_equal(pool,words):continue
                seen.add(tok)
                va=u.copy();va[jj]=p0[mask]
                cap,wc,xc=fit_block(M,pair.feature(va),c);evaluations+=1
                if -cap<best[0]-1.e-12:
                    best=-cap,va.copy(),wc,xc,pool
                    choice=tag
    else:
        gains=[]
    val,un,wn,xn,tab=best
    diag=dict(rows_moved=int(np.count_nonzero(np.any(tab!=words,axis=1))),
              exact_capture_gain_sq=base-val,proposals=evaluations,
              optimizer_iterations=int(oo.nit),optimizer_evaluations=int(oo.nfev),
              peak_proposed_physical_chord=float(np.amax(dn)),
              best_exact_fixed_weight_mask_sq=min(gains,default=0.),choice=choice)
    return un,wn,xn,tab,diag

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--seed-sha",default=PIN)
    p.add_argument("--steps",type=int,default=24)
    p.add_argument("--rows",type=int,default=38)
    p.add_argument("--cycles",type=int,default=2)
    p.add_argument("--refits",type=int,default=3)
    p.add_argument("--radius",type=float,default=.46)
    p.add_argument("--arms",nargs="+",default=("frozen","projective"),choices=("frozen","projective","projective-round"))
    a=p.parse_args()
    assert sha(a.archive)==a.seed_sha
    a.out.mkdir(parents=True,exist_ok=False)
    d=dict(np.load(a.archive,allow_pickle=False));u0=d["u"];w0=d["w"];A0=d["actual"]
    r,b,c=w0.shape; assert (r,b,c)==(33,64,28)
    bits=int(d["bits"]);edges=d["tree_edges"]
    t,pair,edges0=read_target(a.s14)
    n=pair.n
    words0=A0[n:].reshape(r,b,n-1)
    X0=w0.transpose(0,2,1)@pair.feature(u0)
    xx=X0.reshape(-1,len(t))
    R0=t-xx.T@xx
    order=np.argsort([-norm(g@R0) for g in X0],kind="stable").tolist()
    results=dict(seed_sha256=sha(a.archive),s14_sha256=sha(a.s14),initial_E2_Ha=float(norm(R0)),
                 rows=a.rows,cycles=a.cycles,steps=a.steps,refits=a.refits,
                 radius=a.radius,visit_order=order,arms={})
    f=a.out/"receipt.json"
    for arm in a.arms:
        u,w,ws,X,R=u0.copy(),w0.copy(),words0.copy(),X0.copy(),R0.copy()
        visits=[]
        for j in range(a.cycles):
            for g in order if j%2==0 else order[::-1]:
                prev=float(norm(R))
                M=R+X[g].T@X[g]
                v,w2,X2,W,rec=improve(u[g],w[g],ws[g],pair,M,edges,bits,a.rows,a.steps,arm,a.radius)
                u[g],w[g],ws[g]=v,w2,W
                X[g].fill(0.);X[g,:len(X2)]=X2
                R=M-X[g].T@X[g]
                after=float(norm(R)); assert after<=prev+2.e-8,(prev,after)
                rec.update(cycle=j,group=int(g),E2_Ha=after)
                visits.append(rec);print(arm,rec,flush=True)
            out=a.out/f"{arm}-pass{j+1}.npz"
            actual=np.concatenate((A0[:n],ws.reshape(-1,n-1)))
            actualE2=word_e2(w,u,actual,edges,bits)
            assert abs(actualE2-norm(R))<2.e-8
            np.savez_compressed(out,u=u,w=w,bits=bits,tree_edges=edges,actual=actual,words=ws)
            print("pass",arm,j+1,actualE2,sha(out),flush=True)
        fit,trace=refit(t,pair,u,w,a.refits)
        E2=word_e2(fit,u,actual,edges,bits)
        floor=global_projection_floor(t,pair.feature(u))
        assert abs(E2-trace[-1])<2.e-8
        out=a.out/f"{arm}.npz"
        np.savez_compressed(out,u=u,w=fit,bits=bits,tree_edges=edges,actual=actual,words=ws)
        results["arms"][arm]=dict(E2_Ha=E2,global_floor_Ha=floor,output_sha256=sha(out),
                   rows_moved=sum(z["rows_moved"] for z in visits),
                   successful_visits=sum(z["rows_moved"]>0 for z in visits),
                   exact_refits=trace,geometry=visits)
        f.write_text(json.dumps(results,indent=2)+"\n")
        print("final",arm,E2,floor,sha(out),flush=True)

if __name__=="__main__":
    main()
