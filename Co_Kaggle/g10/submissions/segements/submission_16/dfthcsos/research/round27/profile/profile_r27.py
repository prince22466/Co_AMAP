"""Profiled physical FeMoCo retraction with chart-innovation scaling and staged b7 locking."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from scipy.optimize import minimize
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from profiled_angles import profile
from coupled_retract import x_from,gram,pairing,fit_local,group_obj
from wave_profile import word_proposals


def innovation(u,tape,pair,edges):
    """Squared ray motion outside the current normalised packed row span."""
    da,db,cs,sn=tape
    hit=np.broadcast_to(u[None,:,:],(len(u),len(u),u.shape[-1])).copy()
    overlap=u@u.T
    dv=np.empty((*overlap.shape,len(edges)),dtype=float)
    for k in range(len(edges)-1,-1,-1):
        a,b=edges[k]
        aa,bb=hit[:,:,a].copy(),hit[:,:,b].copy()
        dv[:,:,k]=(aa*da[:,k,None]+bb*db[:,k,None])*(2*overlap)
        hit[:,:,a]=aa*cs[:,k,None]+bb*sn[:,k,None]
        hit[:,:,b]=-aa*sn[:,k,None]+bb*cs[:,k,None]
    f=pair.feature(u)
    l,s,_=np.linalg.svd(f,full_matrices=False)
    keep=s>max(s[0]*2e-10,1.e-14)
    inverse=(l[:,keep]/s[keep]).T
    # dv[b,j,k] = <f_j, df_b/dangle_k> .  (l/s)^T maps it to the orthonormal span.
    z=inverse@dv
    entire=2*(da**2+db**2)
    projected=np.einsum("brk,brk->bk",z,z,optimize=True)
    assert np.max(projected-entire,initial=0.)<2.e-8
    return np.maximum(entire-projected,0.), entire


def group_try(words,res,pair,edges,h,c,steps,arm,span=7.,power=.40):
    a0=words*h
    base,u,w,x,tape=profile(a0,res,pair,edges,c,0.,None,h,True)
    _,g0=profile(a0,res,pair,edges,c,0.,None,h)
    moved,entire=innovation(u,tape,pair,edges)
    raw=4*np.square(w@x).sum(axis=1)[:,None]*entire+1.e-10
    innov=4*np.square(w@x).sum(axis=1)[:,None]*np.maximum(.10*entire,moved)+1.e-10
    curve=raw if arm=="old" else innov
    ref=np.median(curve[curve>1.e-8]) if np.any(curve>1.e-8) else 1.
    scale=np.clip((ref/np.maximum(curve,1.e-8))**power,.30,4.)
    cut=int(round(steps*.68))
    plan=[(.30,steps)] if arm in ("old","metric") else [(.10,cut),(.74,steps-cut)]
    old=(base,words,u,w,x)
    result=old
    key="old"
    opts=dict(maxiter=1,ftol=1.e-12,gtol=1.e-9,maxls=20)
    z=np.zeros(a0.size)
    line=[]
    for penalty,quota in plan:
        def target(v):
            zz=v.reshape(a0.shape)
            e,g=profile(a0+h*scale*zz,res,pair,edges,c,penalty,curve,h)
            return e-base,(g*h*scale).ravel()
        opts["maxiter"]=quota
        sol=minimize(target,z,method="L-BFGS-B",jac=True,
                     bounds=list(zip((-span/scale).ravel(),(span/scale).ravel())),
                     options=opts)
        z=sol.x.copy()
        line.append((z.reshape(a0.shape)*scale,sol.nit,sol.nfev,penalty))
    plans=word_proposals(words,line[-1][0],g0,int(round(2*np.pi/h)),True)
    if len(line)>1:
        # Keep a fixed 22-offer comparison budget in both arms. Replace
        # six split-wave trials with two alternative annealing endpoints.
        plans=plans[:16]
        mod=int(round(2*np.pi/h))
        for mode,d in (("soft",line[0][0]),("midpoint",.5*(line[0][0]+line[-1][0]))):
            for amp in (.70,1.0,1.25):
                q=(words+np.rint(d*amp).astype(np.int64))%mod
                plans.append((q,f"{mode}-{amp:g}"))
    seen={words.tobytes()}
    n=0
    for q,label in plans:
        tag=q.tobytes()
        if tag in seen:continue
        seen.add(tag);n+=1
        e,nu,nw,nx,_=profile(q*h,res,pair,edges,c,0.,None,h,True)
        if e<result[0]-1.e-12:
            result=(e,q,nu,nw,nx);key=label
    return *result,dict(proposals=n,accepted=key,iterations=[r[1] for r in line],
                        evaluations=[r[2] for r in line],penalties=[r[3] for r in line],
                        normal_to_total=float(moved.sum()/max(1.e-18,entire.sum())))


def run(t,pair,u0,w0,words0,edges,bits,tab0,order,steps,sweeps,arm,power,span):
    u=u0.copy();w=w0.copy();words=words0.copy()
    x=x_from(u,w,pair);res=t-gram(x)
    h=np.pi/(1<<(bits-1));trace=[]
    for g in order:
        res+=x[g].T@x[g]
        old=group_obj(x[g],res)
        v,k,nu,nw,nx,rec=group_try(words[g],res,pair,edges,h,w.shape[-1],steps,arm,span,power)
        assert v <= old+2.e-8,(v,old)
        rec.update(group=int(g),switches=int(np.count_nonzero(words[g]!=k)),gain_sq=old-v)
        u[g],w[g],x[g],words[g]=nu,nw,nx,k
        res-=x[g].T@x[g]
        rec["E2_Ha"]=float(norm(res))
        trace.append(rec);print(arm,rec,flush=True)
    refits=[]
    for _ in range(sweeps):
        _,w,x=fit_local(u,w,t,pair,1)
        refits.append(float(norm(t-gram(x))))
    actual=np.concatenate((tab0[:pair.n],words.reshape(-1,len(edges))))
    exact=word_e2(w,u,actual,edges,bits)
    np.testing.assert_allclose(exact,refits[-1],atol=2.e-8,rtol=0.)
    return dict(u=u,w=w,bits=np.array(bits),actual=actual,words=words,tree_edges=edges),trace,refits,exact


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=85);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--power",type=float,default=.4);p.add_argument("--span",type=float,default=7.)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--arms",nargs="+",default=("anneal",),choices=("old","metric","anneal"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    order=[g for s in pairing(x,t-gram(x)) for g in s]
    if a.reverse:order.reverse()
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hs(a.seed),s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                steps=a.steps,sweeps=a.sweeps,power=a.power,span=a.span,order=order,arms={})
    f=a.out/"receipt.json"
    print("Starting",first,order,flush=True)
    for arm in a.arms:
        out=a.out/f"{arm}.npz"
        arrays,trace,refits,exact=run(t,pair,u,w,tab[pair.n:].reshape(*w.shape[:2],-1),
                          e,bits,tab,order,a.steps,a.sweeps,arm,a.power,a.span)
        np.savez_compressed(out,**arrays)
        lo=global_projection_floor(t,pair.feature(arrays["u"]))
        ct=costs(arrays["actual"],w.shape,bits)[:8]
        result["arms"][arm]=dict(E2_Ha=exact,trace=trace,refits=refits,output_sha256=hs(out),bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,exact,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
