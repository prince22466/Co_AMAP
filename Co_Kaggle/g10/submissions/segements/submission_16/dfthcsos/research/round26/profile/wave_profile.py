"""Profiled b7 FeMoCo retraction with metric scaling and split lattice waves."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import norm
from profiled_angles import profile
from coupled_retract import x_from,gram,pairing,fit_local,group_obj
from teacher_union import global_projection_floor, costs, word_e2
from quantized_pursuit import read_target


def word_proposals(words,dc,slope,scale,structured):
    """Integer trials on one shared-wave line, then a two-wave row partition."""
    r,m=words.shape; seen={words.tobytes()}; cand=[]
    def add(amp,name):
        t=(words+np.rint(dc*amp).astype(np.int64))%scale
        tag=t.tobytes()
        if tag in seen:return
        seen.add(tag);cand.append((t,name))
    for f in (.35,.5,.65,.8,.9,1.,1.1,1.22,1.4,1.6):
        add(f,f"line-{f:g}")
    if structured:
        # Seed groups by each row's score-direction alignment per integer move.
        # This is a proposal partition, not a proxy acceptance criterion.
        k=np.maximum(np.sum(np.abs(dc),axis=1),1.e-12)
        merit=-np.einsum("ij,ij->i",dc,slope)/k
        hi=None
        for splitter in (.5,.74):
            count=max(1,int(splitter*r)); ix=np.argsort(merit,kind="stable")
            hi=np.zeros(r,dtype=bool);hi[ix[-count:]]=True
            for a,b in ((1.,.52),(.75,1.12),(1.2,.82),(1.4,.65),(.95,1.42),(1.,0.)):
                add(np.where(hi,a,b)[:,None],f"split-{splitter:g}-{a:g}-{b:g}")
    return cand


def solve_group(words,res,pair,edges,c,h,arm,step,power=.25,span=5.):
    a0=words*h
    base,u,w,x,tape=profile(a0,res,pair,edges,c,0.,None,h,True)
    _,g0=profile(a0,res,pair,edges,c,0.,None,h)
    fields=(tape[0]**2+tape[1]**2)
    curve=8.*np.square(w@x).sum(axis=1)[:,None]*fields+1.e-10
    m=int(round(2*np.pi/h))
    if arm=="frozen":
        return base,words,u,w,x,dict(accepted="frozen",nfev=0,nit=0,proposals=0)
    # Estimate the scale of a packed-ray move, then cap the geometric
    # scaling so nothing can turn a steep local degree of freedom off.
    reference=np.median(curve[curve>1.e-8]) if np.any(curve>1.e-8) else 1.
    scale=np.clip((reference/np.maximum(curve,1.e-8))**power,.30 if power>.25 else .38,4.0 if power>.25 else 2.4)
    if arm=="wave":scale=np.ones_like(scale)
    def target(flat):
        z=flat.reshape(a0.shape)
        v,g=profile(a0+h*scale*z,res,pair,edges,c,.30,curve,h)
        return v-base, (g*h*scale).ravel()
    f=minimize(target,np.zeros(a0.size),method="L-BFGS-B",jac=True,
        bounds=list(zip((-span/scale).ravel(),(span/scale).ravel())),
        options=dict(maxiter=step,ftol=1.e-12,gtol=1.e-9,maxls=20))
    d=f.x.reshape(a0.shape)*scale
    best=(base,words,u,w,x); chosen="old"
    pp=word_proposals(words,d,g0,m,True)
    for k,label in pp:
        v,nu,nw,nx,_=profile(k*h,res,pair,edges,c,0.,None,h,True)
        if v<best[0]-1.e-12:
            best=(v,k,nu,nw,nx);chosen=label
    return *best,dict(accepted=chosen,nfev=f.nfev,nit=f.nit,proposals=len(pp))


def run(t,pair,u0,w0,words0,edges,bits,tab0,order,steps,sweeps,arm,power=.25,span=5.):
    u=u0.copy();w=w0.copy();words=words0.copy()
    x=x_from(u,w,pair);res=t-gram(x)
    h=np.pi/(1<<(bits-1));trace=[]
    for g in order:
        res+=x[g].T@x[g]
        old=group_obj(x[g],res)
        v,k,nu,nw,nx,rec=solve_group(words[g],res,pair,edges,w.shape[-1],h,arm,steps,power,span)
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
    p.add_argument("--steps",type=int,default=35);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--power",type=float,default=.25);p.add_argument("--span",type=float,default=5.)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--arms",nargs="+",default=("frozen","metric"),choices=("frozen","wave","metric"))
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
