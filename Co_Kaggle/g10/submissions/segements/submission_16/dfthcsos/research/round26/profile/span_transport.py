"""Finite FeMoCo ray repairs with fitted-span transport and exact acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from profiled_angles import profile
from coupled_retract import x_from,gram,pairing,fit_local,group_obj
from teacher_union import global_projection_floor, costs, word_e2
from quantized_pursuit import read_target
from joint_quantized import row_merit, forward, reverse
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from wave_profile import solve_group


def dual_frame(f):
    l,s,v=np.linalg.svd(f,full_matrices=False)
    if s[-1]<max(2.e-10*s[0],1.e-14):
        return None,None
    normals=(l/s)@v
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    return v,normals


def transport(f,new,index,x):
    """Retained-span orthocomplement transport for row replacement."""
    v,n=dual_frame(f)
    if v is None:
        return None
    d=n[index]
    projections=np.einsum("ij,ij->i",new,d)
    o=new-(new@v.T)@v+projections[:,None]*d
    lengths=np.linalg.norm(o,axis=1)
    sign=np.where(projections>=0,1.,-1.)
    z=sign[:,None]*o/np.maximum(lengths[:,None],1.e-15)
    return z-d, d@x.T,lengths


def exact_offers(words,x,w,res,pair,edges,h,top=6,order_by="transport"):
    bits_count=int(round(2*np.pi/h)); B,J=words.shape
    uu,tape=forward(words*h,edges,pair.n);f=pair.feature(uu)
    d=x.T@x-res
    deriv=pair.unpack(4.*w@(x@d))
    g=reverse(2*np.einsum("ijk,ik->ij",deriv,uu,optimize=True),tape,edges)
    # Include bins with large floor-normalized gradient and large absolute gradient.
    radius=np.sqrt(np.maximum(tape[0]**2+tape[1]**2,1.e-12))
    cols=np.concatenate((np.argsort(np.abs(g),axis=1)[:,-top:],np.argsort(np.abs(g)/radius,axis=1)[:,-top:]),axis=1)
    ix=np.unique(np.column_stack((np.repeat(np.arange(B),cols.shape[1]),cols.ravel())),axis=0)
    # Check both signs; a fitted-span move need not agree with the frozen sign.
    ix=np.repeat(ix,2,axis=0)
    rows,aa=ix.T
    sign=np.tile((-1,1),len(rows)//2)
    cand=words[rows].copy()
    cand[np.arange(len(rows)),aa]=(cand[np.arange(len(rows)),aa]+sign)%bits_count
    new=pair.feature(reconstruct_u_vectors(cand/(bits_count//2),edges))
    if order_by=="transport":
        delivered=transport(f,new,rows,x)
        if delivered is None:
            return []
        delta,a,lengths=delivered
    else:
        delta=new-f[rows]
        a=w[rows]
        lengths=np.ones(len(rows))
    ww=a@x
    scored=row_merit(delta,ww,ww@d,np.square(a).sum(axis=1),d)
    seen=set(); trial=[]
    for j in np.argsort(scored,kind="stable"):
        if lengths[j]<1.e-10 or rows[j] in seen:continue
        seen.add(rows[j]);trial.append((int(rows[j]),cand[j],float(scored[j])))
    return trial


def repair(words,best,res,pair,edges,h,c,sweeps,order_by):
    trace=[]
    for s in range(sweeps):
        v,ts,u,w,x=best
        options=exact_offers(ts,x,w,res,pair,edges,h,6,order_by)
        if not options:break
        prefix=sum(o[-1]<-1.e-11 for o in options)
        best1=best; take="none";count=0
        def add(t,label):
            nonlocal best1,take,count
            z,nu,nw,nx,_=profile(t*h,res,pair,edges,c,0.,None,h,True);count+=1
            if z<best1[0]-1.e-12:
                best1=(z,t,nu,nw,nx);take=label
        # A transport-gain ranking isn't a gate. Exact profile on both
        # profitable and best weak offers can admit latent row changes.
        for k in sorted({min(k,len(options)) for k in (1,4,10,20,32,prefix)}-{0}):
            t=ts.copy()
            for row,vec,_ in options[:k]:
                t[row]=vec
            add(t,f"prefix-{k}")
        for k,(row,vec,_) in enumerate(options[1:6],1):
            t=ts.copy();t[row]=vec;add(t,f"single-{k}")
        best=best1
        trace.append(dict(step=s,take=take,offered=len(options),transport_positive=prefix,
                          exact_candidates=count,gain_sq=v-best[0]))
        if take=="none":break
    return best,trace


def run(t,pair,u0,w0,words0,edges,bits,tab0,order,arms,steps,sweeps,repair_sweeps):
    u=u0.copy();w=w0.copy();words=words0.copy()
    x=x_from(u,w,pair);res=t-gram(x)
    h=np.pi/(1<<(bits-1));trace=[]
    for g in order:
        res+=x[g].T@x[g];old=group_obj(x[g],res)
        if steps>0:
            v,k,nu,nw,nx,rec=solve_group(words[g],res,pair,edges,w.shape[-1],h,"metric",steps)
        else:
            v,nu,nw,nx,_=profile(words[g]*h,res,pair,edges,w.shape[-1],0.,None,h,True)
            k=words[g].copy();rec={}
        if arms!="none":
            (v,k,nu,nw,nx),ss=repair(words[g],(v,k,nu,nw,nx),res,pair,edges,h,w.shape[-1],repair_sweeps,arms)
            rec["repair"]=ss
        assert v <= old+2.e-8,(v,old)
        rec.update(group=int(g),switches=int(np.count_nonzero(words[g]!=k)),gain_sq=old-v)
        u[g],w[g],x[g],words[g]=nu,nw,nx,k
        res-=x[g].T@x[g];rec["E2_Ha"]=float(norm(res))
        trace.append(rec);print(arms,rec,flush=True)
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
    p.add_argument("--steps",type=int,default=0);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--repair-sweeps",type=int,default=2)
    p.add_argument("--arms",nargs="+",default=("none","fixed","transport"),choices=("none","fixed","transport"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    order=[g for s in pairing(x,t-gram(x)) for g in s]
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hs(a.seed),s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                steps=a.steps,sweeps=a.sweeps,repair_sweeps=a.repair_sweeps,order=order,arms={})
    f=a.out/"receipt.json"
    print("Starting",first,order,flush=True)
    for arm in a.arms:
        out=a.out/f"{arm}.npz"
        arrays,trace,refits,exact=run(t,pair,u,w,tab[pair.n:].reshape(*w.shape[:2],-1),
                          e,bits,tab,order,arm,a.steps,a.sweeps,a.repair_sweeps)
        np.savez_compressed(out,**arrays)
        lo=global_projection_floor(t,pair.feature(arrays["u"]))
        ct=costs(arrays["actual"],w.shape,bits)[:8]
        result["arms"][arm]=dict(E2_Ha=exact,trace=trace,refits=refits,output_sha256=hs(out),bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,exact,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
