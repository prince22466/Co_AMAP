"""Simultaneous FeMoCo fit: gradually penalize distance from the angle lattice."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from scipy.optimize import minimize
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from lattice_adam import forward, backward
from shared_chart import refit

SHA="2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d"


def full(part,w,edges,p,lam,vec):
    r,b,c=w.shape
    u,cache=forward(part,edges,p.n)
    u=u.reshape(r,b,p.n)
    f=p.feature(u);a=(w.transpose(0,2,1)@f).reshape(r*c,-1)
    g=a@a.T;z=a@vec
    loss=float(np.vdot(g,g)-2*np.sum(z*z*lam)+lam@lam)
    dg=4*(g@a-(z*lam)@vec.T).reshape(r,c,-1)
    dw=f@dg.transpose(0,2,1)
    du=2*np.einsum("...ij,...j->...i",p.unpack(w@dg),u,optimize=True)
    dg=backward(du.reshape(-1,p.n),cache,edges)
    return loss,u,dg,dw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=30);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--rank",type=int,default=420)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w.shape;nn=len(t)
    ev,vec=eigh(t,subset_by_index=(nn-a.rank,nn-1),check_finite=False)
    tail=norm(t-(vec*ev)@vec.T)
    delta=2*np.pi/(1<<bits)
    theta=d["actual"][n:].astype(float)*delta
    sz=theta.size
    wg=np.maximum(.08,np.linalg.norm(w,axis=2))
    tscale=np.repeat(np.sqrt(wg).reshape(-1,1),theta.shape[1],axis=1)
    wscale=(1.75*np.linalg.norm(w,axis=(1,2),keepdims=True)/(b*c)**.5+.04)**.25
    current=np.concatenate(((theta*tscale).ravel(),(w*wscale).ravel()))
    best=None
    records={}
    for i,rho in enumerate((0.,2.e-8,1.e-7,5.e-7,2.e-6,1.e-5)):
        def fn(q):
            th=q[:sz].reshape(theta.shape)/tscale
            ww=q[sz:].reshape(w.shape)/wscale
            loss,u0,dt,dw=full(th,ww,edges,pair,ev,vec)
            phi=th*(np.pi/delta)
            if rho:
                loss+=rho*np.sum(np.sin(phi)**2)
                dt+=rho*(np.pi/delta)*np.sin(2*phi)
            return loss,np.concatenate(((dt/tscale).ravel(),(dw/wscale).ravel()))
        if i==1:
            val,dr=fn(current)
            rng=np.random.default_rng(42).standard_normal(len(current))
            rng/=norm(rng)
            e=3.e-5; slope=(fn(current+e*rng)[0]-fn(current-e*rng)[0])/(2*e)
            np.testing.assert_allclose(slope,dr@rng,atol=2.e-8,rtol=3.e-4)
        opt=minimize(fn,current,method="L-BFGS-B",jac=True,
                    options=dict(maxiter=a.steps,maxls=24,gtol=1.e-9,ftol=1.e-13,maxcor=14))
        current=opt.x.copy()
        ph=current[:sz].reshape(theta.shape)/tscale
        ww=current[sz:].reshape(w.shape)/wscale
        ua=forward(ph,edges,n)[0].reshape(u.shape)
        xx=(ww.transpose(0,2,1)@pair.feature(ua)).reshape(r*c,-1)
        ce=norm(t-xx.T@xx)
        ints=np.rint(ph/delta).astype(np.int64)%(1<<bits)
        vv=forward(ints*delta,edges,n)[0].reshape(u.shape)
        ff,tr=refit(t,pair,vv,ww,a.sweeps)
        allwords=np.concatenate((d["actual"][:n],ints))
        e2=word_e2(ff,vv,allwords,edges,bits)
        assert abs(e2-tr[-1])<2.e-8
        rec=dict(rho=rho,E2_exact_Ha=e2,training_iterations=int(opt.nit),trace=tr,shape=list(ff.shape),
            continuous_Ha=ce,phase_rms_grid_error=float(np.sqrt(np.mean((ph/delta-np.rint(ph/delta))**2))))
        if best is None or e2<best[0]:
            pth=a.out/"best.npz"
            px=costs(allwords,ff.shape,bits)[0]
            lo=global_projection_floor(t,pair.feature(vv))
            np.savez_compressed(pth,u=vv,w=ff,tree_edges=edges,bits=bits,actual=allwords,
                                words=ints.reshape(r,b,-1))
            rec.update(global_projection_floor_Ha=lo,resources=[px],
                       archive_sha256=hashlib.sha256(pth.read_bytes()).hexdigest())
            best=(e2,rec)
        records[str(i)]=rec
        print(i,rec,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SHA,
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=records,best=best[1],
        target_truncation_rank=a.rank,target_truncation_residual_Ha=tail,phase_iterations=a.steps),indent=2)+"\n")

if __name__=="__main__":
    main()
