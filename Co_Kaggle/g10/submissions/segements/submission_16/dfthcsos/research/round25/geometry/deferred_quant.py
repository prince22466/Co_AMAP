"""Delay FeMoCo b7 projection across physical manifold sweeps, then repair exact words."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from scipy.optimize import minimize
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from coupled_retract import (
    x_from,gram,group_obj,fit_local,pairing,lattice,retraction,encode,
)

def continuous_pass(t,pair,u,w,blocks,steps):
    x=x_from(u,w,pair); residual=t-gram(x)
    trace=[]
    for ix in blocks:
        sel=np.asarray(ix)
        residual+=gram(x[sel])
        old=group_obj(x[sel],residual)
        fr,bw,bx=fit_local(u[sel],w[sel],residual,pair,1)
        p,obj=retraction(u[sel],bw,pair,residual)
        sol=minimize(obj,p,method="L-BFGS-B",jac=True,
                    options={"maxiter":steps,"maxls":20,"ftol":1.e-13,"gtol":1.e-8})
        a=sol.x[:u[sel].size].reshape(u[sel].shape)
        a/=np.linalg.norm(a,axis=-1,keepdims=True)
        wx=sol.x[u[sel].size:].reshape(bw.shape)
        ff,nw,nx=fit_local(a,wx,residual,pair,1)
        best=(ff,a,nw,nx) if ff<fr-1.e-12 else (fr,u[sel],bw,bx)
        v,uu,ww,xx=best
        assert v<=old+1.e-9
        u[sel],w[sel],x[sel]=uu,ww,xx
        residual-=gram(x[sel])
        trace.append(dict(groups=ix,E2_Ha=float(norm(residual)),nfev=int(sol.nfev),
                          nit=int(sol.nit),accepted=bool(ff<fr-1.e-12)))
        print("continuous",trace[-1],flush=True)
    return u,w,trace

def restore_exact(t,pair,edges,bits,start_u,start_w,word0,ori,ow,blocks,sweeps):
    u=start_u.copy();w=start_w.copy()
    words=word0.copy();x=x_from(u,w,pair); residual=t-gram(x)
    trace=[]
    for ix in blocks:
        sel=np.asarray(ix)
        residual+=gram(x[sel])
        old=group_obj(x[sel],residual)
        f,ww,xx=fit_local(u[sel],w[sel],residual,pair,1)
        best=(f,words[sel],u[sel],ww,xx,0.)
        # Explore from exact accepted seed to the delayed continuous orbitals.
        for alpha in (.25,.5,.75,1.,1.25):
            z,zu=encode((1-alpha)*start_u[sel]+alpha*ori[sel],edges,bits)
            v,zw,zx=fit_local(zu,ow[sel] if alpha>.5 else w[sel],residual,pair,1)
            if v<best[0]-1.e-12: best=(v,z,zu,zw,zx,alpha)
        v,z,zu,zw,zx,chosen=best
        trial=lattice(zu,zw,z,residual,pair,edges,bits,2)
        if trial[0]<v-1.e-12:
            v,z,zu,zw,zx,lat=trial
        else:
            lat=[]
        assert v<=old+1.e-9
        words[sel],u[sel],w[sel],x[sel]=z,zu,zw,zx
        residual-=gram(x[sel])
        trace.append(dict(groups=ix,E2_Ha=float(norm(residual)),alpha=chosen,lattice=lat))
        print("exact",trace[-1],flush=True)
    final=[]
    for _ in range(sweeps):
        _,w,x=fit_local(u,w,t,pair,1)
        final.append(float(norm(t-gram(x))))
    return words,u,w,trace,final

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=22)
    p.add_argument("--sweeps",type=int,default=3);p.add_argument("--delay",type=int,default=2)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.source,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    n=pair.n;e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    pairs=pairing(x,t-gram(x)); singles=[(g,) for p0 in pairs for g in p0]
    hf=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hf(a.source),s14_sha256=hf(a.s14),scope=__doc__,
                initial_E2_Ha=first,steps=a.steps,sweeps=a.sweeps,delay=a.delay,arms={})
    f=a.out/"receipt.json"
    u1=u.copy();w1=w.copy()
    hist=[]
    for j in range(a.delay):
        blocks=singles if j%2==0 else pairs
        order=blocks if j%2==0 else blocks[::-1]
        u1,w1,logs=continuous_pass(t,pair,u1,w1,order,a.steps)
        hist.append(logs)
    words,uf,wf,trace,refits=restore_exact(t,pair,e,bits,u,w,tab[n:].reshape(*w.shape[:2],-1),
                                u1,w1,pairs,a.sweeps)
    actual=np.concatenate([tab[:n],words.reshape(-1,len(e))])
    err=word_e2(wf,uf,actual,e,bits)
    np.testing.assert_allclose(err,refits[-1],atol=2.e-8,rtol=0.)
    lo=global_projection_floor(t,pair.feature(uf));ct=costs(actual,wf.shape,bits)[:8]
    out=a.out/"delayed.npz";np.savez_compressed(out,u=uf,w=wf,actual=actual,
                                              bits=np.array(bits),tree_edges=e,words=words)
    result["arms"]["delayed"]=dict(E2_Ha=err,trace=trace,continuous=hist,refits=refits,output_sha256=hf(out),
                                  bounds={"union_Ha":lo},compiler=ct)
    f.write_text(json.dumps(result,indent=2)+"\n")
    print("Final exact words E2",err,"mask floor",lo,ct[0],flush=True)

if __name__=="__main__":
    main()
