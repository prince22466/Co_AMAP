"""Exact small-word FeMoCo search with coefficient refitting at each trial."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular, eigh, norm
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from profiled_angles import profile
from coupled_retract import x_from,gram,pairing,fit_local,group_obj
from joint_quantized import forward
from profile_r27 import innovation


def profiled_block(s,t,c):
    """Orthonormalize packed features without computing a tall SVD."""
    l=cholesky((s+s.T)*.5,lower=True,check_finite=False)
    if np.min(np.diag(l)) < 1.e-6:
        raise np.linalg.LinAlgError("rank-deficient trial")
    w=solve_triangular(l,t,lower=True,check_finite=False)
    b=solve_triangular(l,w.T,lower=True,check_finite=False).T
    e=eigh((b+b.T)*.5,eigvals_only=True,check_finite=False,
           subset_by_index=(max(0,len(s)-c),len(s)-1))
    e=np.maximum(e,0.)
    return -float(np.vdot(e,e))


def offers(words,g,curve):
    weight=np.sqrt(np.maximum(curve,1.e-10))
    top=np.argsort(np.abs(g)/weight,axis=1,kind="stable")[:,-4:][:,::-1]
    result=[]
    for i,ix in enumerate(top):
        w=words[i];d=-np.where(g[i,ix]>=0.,1,-1)
        for k in range(len(ix)):
            for a in ((-1,1,2) if k<2 else (1,)):
                u=w.copy();u[ix[k]]+=a*d[k];result.append(u)
        for k in range(1,len(ix)):
            u=w.copy();u[ix[0]]+=d[0];u[ix[k]]+=d[k];result.append(u)
        # One common step along three adjacent strong directions.
        u=w.copy();u[ix[:3]]+=d[:3];result.append(u)
    return np.asarray(result).reshape(len(words),-1,words.shape[1])


def neighbors(words,res,pair,edges,h,c,arm):
    a0=words*h
    base,u,w,x,tape=profile(a0,res,pair,edges,c,0.,None,h,True)
    if arm=="frozen":
        return base,words,u,w,x,dict(accepted=0,proposals=0)
    _,g=profile(a0,res,pair,edges,c,0.,None,h)
    moved,entire=innovation(u,tape,pair,edges)
    curve=4.*np.square(w@x).sum(axis=1)[:,None]*np.maximum(.10*entire,moved)+1.e-10
    mod=int(round(2*np.pi/h))
    trials=offers(words,g,curve)%mod
    r,k,_=trials.shape; d=pair.n*(pair.n+1)//2
    points=forward(trials.reshape(r*k,-1)*h,edges,pair.n)[0].reshape(r,k,pair.n)
    Z=pair.feature(points).reshape(r*k,d)
    ZR=Z@res
    Z=Z.reshape(r,k,d);ZR=ZR.reshape(r,k,d)
    f=pair.feature(u);fR=f@res
    G=f@f.T;T=fR@f.T
    result=words.copy();value=profiled_block(G,T,c)
    assert abs(base-value)<2.e-8,(base,value)
    ranks=np.max(np.abs(g)*h/np.sqrt(np.maximum(curve,1.e-10)),axis=1)
    n=0
    controls=[]
    for i in np.argsort(ranks,kind="stable")[::-1]:
        winner=None
        cross=Z[i]@f.T; crossR=ZR[i]@f.T
        diag=np.einsum("kd,kd->k",Z[i],Z[i])
        diagR=np.einsum("kd,kd->k",Z[i],ZR[i])
        G1=G.copy();T1=T.copy()
        for j in range(k):
            G1[i,:]=G1[:,i]=cross[j];G1[i,i]=diag[j]
            T1[i,:]=T1[:,i]=crossR[j];T1[i,i]=diagR[j]
            try:v=profiled_block(G1,T1,c)
            except np.linalg.LinAlgError: continue
            if v<value-1.e-12:
                winner=j,G1.copy(),T1.copy();value=v
        if winner is not None:
            j,G,T=winner;result[i]=trials[i,j]
            f[i]=Z[i,j];fR[i]=ZR[i,j];n+=1
            controls.append((int(i),int(j),value))
    v,nu,nw,nx,_=profile(result*h,res,pair,edges,c,0.,None,h,True)
    assert abs(v-value)<2.e-8
    assert v<=base+2.e-8
    return v,result,nu,nw,nx,dict(accepted=n,proposals=r*k,accepted_trials=controls)


def run(t,pair,u0,w0,words0,edges,bits,tab0,order,passes,sweeps,arm):
    u=u0.copy();w=w0.copy();words=words0.copy()
    x=x_from(u,w,pair);res=t-gram(x)
    h=np.pi/(1<<(bits-1));trace=[]
    for k in range(passes):
        for g in order[::-1] if k%2 else order:
            res+=x[g].T@x[g]
            old=group_obj(x[g],res)
            v,tw,nu,nw,nx,rec=neighbors(words[g],res,pair,edges,h,w.shape[-1],arm)
            assert v <= old+2.e-8,(v,old)
            rec.update(group=int(g),sweep=k,switches=int(np.count_nonzero(words[g]!=tw)),gain_sq=old-v)
            u[g],w[g],x[g],words[g]=nu,nw,nx,tw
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
    p.add_argument("--passes",type=int,default=2);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=("frozen","exact"),choices=("frozen","exact"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    order=[g for s in pairing(x,t-gram(x)) for g in s]
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hs(a.seed),s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                passes=a.passes,sweeps=a.sweeps,order=order,arms={})
    f=a.out/"receipt.json"
    print("Starting",first,order,flush=True)
    for arm in a.arms:
        out=a.out/f"{arm}.npz"
        arrays,trace,refits,exact=run(t,pair,u,w,tab[pair.n:].reshape(*w.shape[:2],-1),
                          e,bits,tab,order,a.passes,a.sweeps,arm)
        np.savez_compressed(out,**arrays)
        lo=global_projection_floor(t,pair.feature(arrays["u"]))
        ct=costs(arrays["actual"],w.shape,bits)[:8]
        result["arms"][arm]=dict(E2_Ha=exact,trace=trace,refits=refits,output_sha256=hs(out),bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,exact,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
