"""Co-train group chemistry and residual-space coverage on a movable ray cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm
from scipy.optimize import minimize
from quantized_pursuit import read_target, quantize
from teacher_union import global_projection_floor, costs, word_e2
from physical_span import model as span_model
from shared_chart import refit

SEED="e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87"

def fixed_variation(x,pair,w,base,ev,vec):
    r,k,c=w.shape
    mag=np.linalg.norm(x,axis=1,keepdims=True)
    u=x/mag
    f=pair.feature(u).reshape(r,k,-1)
    A=(base+w.transpose(0,2,1)@f).reshape(r*c,-1)
    M=A@A.T; Z=A@vec
    loss=float(np.vdot(M,M)-2*np.sum(Z*Z*ev)+ev@ev)
    grad=4*(M@A-(Z*ev)@vec.T).reshape(r,c,-1)
    du=2*np.einsum("bij,bj->bi",pair.unpack((w@grad).reshape(r*k,-1)),u,optimize=True)
    du=(du-u*np.sum(u*du,axis=1,keepdims=True))/mag
    return loss,du

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("s14",type=Path);a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--steps",type=int,default=53);a.add_argument("--slots",type=int,default=3)
    a.add_argument("--sweeps",type=int,default=3);a.add_argument("--rank",type=int,default=420)
    x=a.parse_args();x.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(x.archive.read_bytes()).hexdigest()==SEED
    H,pair,_=read_target(x.s14)
    d=dict(np.load(x.archive,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n;r,b,c=w.shape;k=x.slots
    f=pair.feature(u)
    A=w.transpose(0,2,1)@f
    # Keep the productive original orbital rays; choose only the weakest
    # physical contributions, not necessarily the smallest angle words.
    influence=np.linalg.norm(w@A,axis=-1)
    ix=np.argsort(influence,axis=-1)[:,:k]
    ii=np.arange(r)[:,None]
    mask=np.ones((r,b),bool);mask[ii,ix]=False
    fixed=f[mask]
    V=qr(fixed.T,mode="full",check_finite=False)[0][:,len(fixed):]
    U0=u[ii,ix].reshape(-1,n)
    seed=U0.ravel()
    movew=w[ii,ix]
    base=A-movew.transpose(0,2,1)@f[ii,ix]
    HH=V.T@H;D=HH@V;D=.5*(D+D.T)
    # C C^T can be assembled without keeping the orthogonal complement.
    Kc=2*(HH@HH.T-D@D)
    Kc=.5*(Kc+Kc.T)
    N=len(H)
    ev,vec=eigh(H,subset_by_index=(N-x.rank,N-1),check_finite=False)
    def both(y,rho):
        z=y.reshape(U0.shape)
        v,dv=fixed_variation(z,pair,movew,base,ev,vec)
        if rho:
            h,dh=span_model(z,pair,V,Kc,D,"exact")
            v+=rho*h;dv+=rho*dh
        return float(v),dv.ravel()
    rg=np.random.default_rng(42).standard_normal(len(seed));rg/=norm(rg)
    for rho in (0.,4.):
        d0=5.e-6
        g=both(seed,rho)[1]
        est=(both(seed+d0*rg,rho)[0]-both(seed-d0*rg,rho)[0])/(2*d0)
        np.testing.assert_allclose(est,g@rg,rtol=4.e-4,atol=2.e-8)
    results={}
    for mode in ("fixed","chemistry","joint"):
        rho=4. if mode=="joint" else 0.
        if mode=="fixed":
            raw=U0.copy();niter=0
        else:
            opt=minimize(lambda y:both(y,rho),seed,method="L-BFGS-B",jac=True,
                        options=dict(maxiter=x.steps,maxls=24,gtol=1.e-10,ftol=1.e-13,maxcor=14))
            raw=opt.x.reshape(U0.shape);niter=int(opt.nit)
        raw/=np.linalg.norm(raw,axis=1,keepdims=True)
        words,uu=quantize(raw,edges,bits)
        full=u.copy();full[ii,ix]=uu.reshape(r,k,n)
        ww,trace=refit(H,pair,full,w,x.sweeps)
        aw=d["actual"].copy(); region=aw[n:].reshape(r,b,n-1)
        region[ii,ix]=words.reshape(r,k,n-1)
        e2=word_e2(ww,full,aw,edges,bits)
        assert abs(e2-trace[-1])<2.e-8
        lo=global_projection_floor(H,pair.feature(full))
        px=costs(aw,ww.shape,bits)[0]
        dest=x.out/f"{mode}.npz"
        np.savez_compressed(dest,u=full,w=ww,tree_edges=edges,bits=bits,actual=aw,words=region)
        rec=dict(training_iterations=niter,objective_span_weight=rho,E2_exact_Ha=e2,trace=trace,
            union_relaxed_floor_Ha=lo,resources=[px],shape=list(ww.shape),
            archive_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            changed_rows=int(np.sum(np.any(aw[n:]!=d["actual"][n:],axis=-1))))
        results[mode]=rec
        print(mode,rec,flush=True)
        (x.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SEED,
            target_sha256=hashlib.sha256(x.s14.read_bytes()).hexdigest(),
            slots_per_group=k,sweeps=x.sweeps,arms=results),indent=2)+"\n")

if __name__=="__main__":
    main()
