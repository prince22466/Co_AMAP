"""Variable-splitting experiment on the original quantized FeMoCo orbital chart."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from scipy.optimize import minimize
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from lattice_homotopy import full
from lattice_adam import forward
from shared_chart import refit
from global_fit import objective as manifold

SEED="592f96846c3eb8d1e8a2ae7c8eec126e6289cf3361dfb54f5fe459e70157a291"

def real_chart(vec,edges,delta,reference,bits):
    x=vec.copy()
    th=np.zeros((len(x),len(edges)))
    for k in range(len(edges)-1,-1,-1):
        a,b=edges[k]
        va,vb=x[:,a].copy(),x[:,b].copy()
        th[:,k]=np.arctan2(vb,va)/delta
        x[:,a]=np.hypot(va,vb);x[:,b]=0.
    modulo=1<<bits
    return reference+(th-reference+modulo/2)%modulo-modulo/2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=27);p.add_argument("--phases",type=int,default=5)
    p.add_argument("--sweeps",type=int,default=2);p.add_argument("--rank",type=int,default=420)
    p.add_argument("--warm",type=int,default=0)
    p.add_argument("--variant",choices=("continuous","dual","penalty","all"),default="all")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==SEED
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.archive,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w.shape;nn=len(t)
    ev,vec=eigh(t,subset_by_index=(nn-a.rank,nn-1),check_finite=False)
    tail=norm(t-(vec*ev)@vec.T)
    delta=2*np.pi/(1<<bits)
    word=d["actual"][n:].astype(float)
    sz=word.size
    strength=np.maximum(.08,np.linalg.norm(w,axis=2))
    tscale=np.repeat(np.sqrt(strength).reshape(-1,1),word.shape[1],axis=1)*delta
    wscale=(1.75*np.linalg.norm(w,axis=(1,2),keepdims=True)/(b*c)**.5+.04)**.25
    local=(strength/np.median(strength)).clip(.25,4).reshape(-1,1)
    def decode(ints):
        return forward(ints*delta,edges,n)[0].reshape(u.shape)
    base,dtrace=refit(t,pair,u,w,a.sweeps)
    E0=word_e2(base,u,d["actual"],edges,bits)
    assert abs(E0-dtrace[-1])<2.e-8
    print("base",E0,"tail",tail,flush=True)
    records={}
    warm_v=word.copy(); warm_w=w.copy()
    if a.warm:
        u_scale=np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),.10)**.5
        p0=np.concatenate(((u*u_scale).ravel(),(w*wscale).ravel()))
        prm=(r,b,c,n,u_scale,wscale)
        sol=minimize(lambda q:manifold(q,u,pair,prm,vec,ev),p0,
                     method="L-BFGS-B",jac=True,
                     options=dict(maxiter=a.warm,maxls=24,gtol=1.e-10,ftol=1.e-13,maxcor=14))
        uz=sol.x[:r*b*n].reshape(u.shape)/u_scale
        uz/=np.linalg.norm(uz,axis=-1,keepdims=True)
        wz=sol.x[r*b*n:].reshape(w.shape)/wscale
        warm_v=real_chart(uz.reshape(-1,n),edges,delta,word,bits)
        warm_w=wz
        np.testing.assert_allclose(forward(warm_v*delta,edges,n)[0].reshape(u.shape),uz,
                                   rtol=0.,atol=5.e-13)
        xx=(wz.transpose(0,2,1)@pair.feature(uz)).reshape(r*c,-1)
        print("warm manifold true continuous error",norm(t-xx.T@xx),flush=True)
    for mode in ("continuous","penalty","dual") if a.variant=="all" else (a.variant,):
        q0=np.concatenate(((warm_v*tscale).ravel(),(warm_w*wscale).ravel()))
        z=np.rint(warm_v); y=np.zeros_like(z)
        best=None; history=[]
        for phase in range(a.phases):
            rho=0. if mode=="continuous" else (1.3e-7)*(2.2**phase)
            def objective(q):
                v=q[:sz].reshape(word.shape)/tscale
                ww=q[sz:].reshape(w.shape)/wscale
                loss,uu,dt,dw=full(v*delta,ww,edges,pair,ev,vec)
                rr=v-z+y
                if rho:
                    loss+=rho*np.sum(local*rr**2)
                    dt+=2*rho*local*rr/delta
                return float(loss),np.concatenate(((dt*delta/tscale).ravel(),(dw/wscale).ravel()))
            if phase==0 and mode!="continuous":
                rg=np.random.default_rng(42).standard_normal(len(q0));rg/=norm(rg)
                center,_=objective(q0); dt=objective(q0)[1]
                e=4.e-5
                dfd=(objective(q0+e*rg)[0]-objective(q0-e*rg)[0])/(2*e)
                np.testing.assert_allclose(dfd,dt@rg,rtol=4.e-4,atol=2.e-8)
            opt=minimize(objective,q0,method="L-BFGS-B",jac=True,
                        options=dict(maxiter=a.steps,maxls=24,gtol=1.e-10,ftol=1.e-13,maxcor=14))
            q0=opt.x.copy()
            v=q0[:sz].reshape(word.shape)/tscale
            ww=q0[sz:].reshape(w.shape)/wscale
            old=z
            vbar=1.25*v-.25*z if mode=="dual" else v
            z=np.rint(vbar+y)
            if mode=="dual":
                yn=y+vbar-z
                # Preserve the unscaled dual when raising rho for next phase.
                y=yn/2.2
            cand=tuple(dict.fromkeys([(1,),(0,)])) if mode=="dual" else ((1,),)
            for (method,) in cand:
                ints=(z if method else np.rint(v)).astype(np.int64)%(1<<bits)
                uv=decode(ints)
                wfit,tr=refit(t,pair,uv,ww,a.sweeps)
                rounded=float(tr[-1])
                rec=dict(phase=phase,steps=int(opt.nit),mode=mode,prox_multiple=1.25 if mode=="dual" else 1.,
                    used_dual_projection=bool(method and mode=="dual"),rho=rho,rounded_E2_Ha=rounded,
                    residual_rms=norm(v-z)/np.sqrt(sz),dual_step_rms=norm(z-old)/np.sqrt(sz),trace=tr)
                history.append(rec);print(rec,flush=True)
                if best is None or rounded<best[0]:
                    best=(rounded,ints.copy(),uv.copy(),wfit.copy(),rec.copy())
        _,ints,uv,wfit,rec=best
        tab=np.concatenate((d["actual"][:n],ints))
        ec=word_e2(wfit,uv,tab,edges,bits);assert abs(ec-best[0])<2.e-8
        lo=global_projection_floor(t,pair.feature(uv))
        px=costs(tab,wfit.shape,bits)[0]
        dest=a.out/f"{mode}.npz"
        np.savez_compressed(dest,u=uv,w=wfit,tree_edges=edges,bits=bits,actual=tab,words=ints.reshape(r,b,-1))
        records[mode]=dict(record=rec,history=history,E2_exact_Ha=ec,global_projection_floor_Ha=lo,
            resources=[px],shape=list(wfit.shape),archive_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        print("final",1+(ec/E0-1),mode,ec,lo,px,flush=True)
        (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SEED,
            s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=records,
            frozen_control_E2_Ha=E0,tail_rank=a.rank,tail_Ha=tail,manifold_warm_iterations=a.warm),indent=2)+"\n")

if __name__=="__main__":
    main()
