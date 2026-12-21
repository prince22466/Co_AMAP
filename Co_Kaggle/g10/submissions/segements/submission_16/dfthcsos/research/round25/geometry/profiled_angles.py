"""Variable projection in the FeMoCo b7 chart with lattice-centered annealing."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from scipy.optimize import minimize
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from joint_quantized import forward,reverse
from coupled_retract import x_from,gram,group_obj,fit_local,pairing

def profile(angles,res,pair,edges,c,penalty,curve,h,full=False):
    """Eliminate weights exactly within the active rank-c chart."""
    u,tape=forward(angles,edges,pair.n)
    f=pair.feature(u)
    l,s,v=np.linalg.svd(f,full_matrices=False)
    keep=s>max(s[0]*2.e-10,1.e-14)
    l,s,v=l[:,keep],s[keep],v[keep]
    vr=v@res; ev,vec=eigh(vr@v.T,check_finite=False)
    use=np.flatnonzero(ev>0.)[-c:]
    z=vec[:,use]*np.sqrt(ev[use]); ww=(l/s)@z
    xx=z.T@v
    loss=-float(np.vdot(ev[use],ev[use]))
    if full:
        w=np.zeros((len(f),c)); x=np.zeros((c,f.shape[1]))
        w[:,:len(use)]=ww; x[:len(use)]=xx
        return loss,u,w,x,tape
    gx=4.*((xx@xx.T)@xx-z.T@vr)
    deriv=pair.unpack(ww@gx)
    du=2*np.einsum("...ij,...j->...i",deriv,u,optimize=True)
    dg=reverse(du,tape,edges)
    if penalty:
        # Positive local molecular curvature proxy dK/dangle, common
        # normalization across the same group. Periodic minima are the
        # correctly quantized angles, so no change to physical score.
        k=2.*np.pi/h
        loss+=penalty/k**2*np.sum(curve*(1.-np.cos(k*angles)))
        dg+=penalty/k*curve*np.sin(k*angles)
    return loss,dg

def run(t,pair,u0,w0,words0,edges,bits,tab0,order,steps,sweeps,weight):
    u=u0.copy(); w=w0.copy(); words=words0.copy()
    x=x_from(u,w,pair); res=t-gram(x)
    h=np.pi/(1<<(bits-1)); m=1<<bits
    trace=[]
    for g in order:
        res+=x[g].T@x[g]
        a0=words[g]*h
        val,base_u,base_w,base_x,tape=profile(a0,res,pair,edges,w.shape[-1],0.,None,h,True)
        v=base_w@base_x
        # Unit-radius angle derivative squared. Direction perpendicular to
        # the orbital, so the corresponding packed-ray derivative norm is
        # squared radius times 2. A small floor has no meaning in the score.
        curve=8.*np.square(v).sum(axis=1)[:,None]*(tape[0]**2+tape[1]**2)+1.e-10
        def fn(flat):
            v,g1=profile(a0+h*flat.reshape(a0.shape),res,pair,edges,w.shape[-1],weight,curve,h)
            return v-val,h*g1.ravel()
        start=np.zeros(a0.size)
        fit=minimize(fn,start,method="L-BFGS-B",jac=True,
                   bounds=[(-5.,5.)]*a0.size,
                   options=dict(maxiter=steps,ftol=1.e-12,gtol=1.e-9,maxls=20))
        best=(val,words[g],base_u,base_w,base_x,0.)
        dc=fit.x.reshape(a0.shape)
        for frac in (.5,.8,1.,1.22):
            trial=(words[g]+np.rint(frac*dc).astype(np.int64))%m
            if np.array_equal(trial,words[g]): continue
            v,nu,nw,nx,_=profile(trial*h,res,pair,edges,w.shape[-1],0.,None,h,True)
            if v<best[0]-1.e-12: best=(v,trial,nu,nw,nx,frac)
        v,tw,ou,aw,ox,alpha=best
        old=group_obj(x[g],res)
        assert v<=old+2.e-8
        words[g],u[g],w[g],x[g]=tw,ou,aw,ox
        res-=x[g].T@x[g]
        rec=dict(group=int(g),Ha=float(norm(res)),alpha=alpha,nit=int(fit.nit),
                 nfev=int(fit.nfev),block_improvement_sq=old-v,word_switches=int(np.count_nonzero(words0[g]!=tw)))
        trace.append(rec);print(weight,rec,flush=True)
    refits=[]
    for _ in range(sweeps):
        _,w,x=fit_local(u,w,t,pair,1)
        refits.append(float(norm(t-gram(x))))
    actual=np.concatenate((tab0[:pair.n],words.reshape(-1,len(edges))))
    exact=word_e2(w,u,actual,edges,bits)
    np.testing.assert_allclose(exact,refits[-1],atol=2.e-8,rtol=0.)
    return dict(u=u,w=w,bits=np.array(bits),actual=actual,words=words,tree_edges=edges), trace,refits,exact

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=22);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--penalties",nargs="+",type=float,default=(0.,.30))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    order=[g for s in pairing(x,t-gram(x)) for g in s]
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hs(a.seed),s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                steps=a.steps,sweeps=a.sweeps,order=order,arms={})
    f=a.out/"receipt.json"
    print("Starting",first,order,flush=True)
    for weight in a.penalties:
        arrays,trace,refits,exact=run(t,pair,u,w,tab[pair.n:].reshape(*w.shape[:2],-1),
                          e,bits,tab,order,a.steps,a.sweeps,weight)
        label=f"vp-{weight:g}"
        out=a.out/f"{label}.npz";np.savez_compressed(out,**arrays)
        lo=global_projection_floor(t,pair.feature(arrays["u"]))
        ct=costs(arrays["actual"],w.shape,bits)[:8]
        result["arms"][label]=dict(E2_Ha=exact,trace=trace,refits=refits,output_sha256=hs(out),bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",label,exact,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
