"""Dense simultaneous FeMoCo manifold fit with spectral target approximation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from scipy.optimize import minimize
from quantized_pursuit import read_target, quantize
from teacher_union import global_projection_floor, costs, word_e2
from shared_chart import refit

SHA="2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d"


def objective(q, x0, p, sl, vec, ev, trace=None):
    R,B,C,N,sp,sq=sl
    wu=q[:R*B*N].reshape(R,B,N)/sp
    w=q[R*B*N:].reshape(R,B,C)/sq
    nrm=np.linalg.norm(wu,axis=-1,keepdims=True)
    u=wu/nrm
    f=p.feature(u); a=(w.transpose(0,2,1)@f).reshape(R*C,-1)
    g=a@a.T; z=a@vec
    loss=float(np.vdot(g,g)-2*np.sum(z**2*ev)+ev@ev)
    grad=4*(g@a-(z*ev)@vec.T).reshape(R,C,-1)
    dw=f@grad.transpose(0,2,1)
    du=2*np.einsum("...ij,...j->...i",p.unpack(w@grad),u,optimize=True)
    du=(du-u*np.sum(u*du,axis=-1,keepdims=True))/nrm
    if trace is not None:
        trace.append(loss)
        if len(trace)%10==1: print("eval",len(trace),loss,flush=True)
    return loss,np.concatenate(((du/sp).ravel(),(dw/sq).ravel()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=70);p.add_argument("--rank",type=int,default=420)
    p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w.shape; cache=[];nn=len(t)
    ev,vec=eigh(t,subset_by_index=(nn-a.rank,nn-1),check_finite=False)
    # The target approximation is used only in the fast training objective.
    # Record its true Frobenius tail and accept/report exact E2 below.
    tail=float(norm(t-(vec*ev)@vec.T))
    print("truncation tail",tail,flush=True)
    u_scale=np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),.10)**.5
    w_scale=(1.75*np.linalg.norm(w,axis=(1,2),keepdims=True)/(b*c)**.5+.04)**.25
    y0=np.concatenate(((u*u_scale).ravel(),(w*w_scale).ravel()))
    prm=(r,b,c,n,u_scale,w_scale)
    start,df=objective(y0,u,pair,prm,vec,ev)
    z=np.random.default_rng(42).standard_normal(len(y0));z/=norm(z)
    eps=5.e-5
    fd=(objective(y0+eps*z,u,pair,prm,vec,ev)[0]-objective(y0-eps*z,u,pair,prm,vec,ev)[0])/(2*eps)
    np.testing.assert_allclose(df@z,fd,rtol=4.e-4,atol=2.e-8)
    fn=lambda y:objective(y,u,pair,prm,vec,ev,cache)
    opt=minimize(fn,y0,method="L-BFGS-B",jac=True,
                 options=dict(maxiter=a.steps,maxls=24,gtol=1.e-10,ftol=1.e-13,maxcor=14))
    uy=opt.x[:r*b*n].reshape(u.shape)/u_scale;uy/=np.linalg.norm(uy,axis=-1,keepdims=True)
    wy=opt.x[r*b*n:].reshape(w.shape)/w_scale
    z=(wy.transpose(0,2,1)@pair.feature(uy)).reshape(r*c,-1)
    continuous=float(norm(t-z.T@z))
    print("exact continuous",continuous,flush=True)
    recs={}
    for alpha in (0.,.40,.75,1.,1.15):
        u0=(1-alpha)*u+alpha*uy;u0/=np.linalg.norm(u0,axis=-1,keepdims=True)
        words,uq=quantize(u0.reshape(-1,n),edges,bits);uq=uq.reshape(u.shape)
        w0=(1-alpha)*w+alpha*wy
        ff,trace=refit(t,pair,uq,w0,a.sweeps)
        allwords=np.concatenate((d["actual"][:n],words))
        e2=word_e2(ff,uq,allwords,edges,bits)
        assert abs(e2-trace[-1])<2.e-8
        price=costs(allwords,ff.shape,bits)[0]
        lo=global_projection_floor(t,pair.feature(uq))
        path=a.out/f"a{alpha:.2f}.npz"
        np.savez_compressed(path,u=uq,w=ff,tree_edges=edges,bits=bits,actual=allwords,
                            words=words.reshape(r,b,-1))
        recs[path.stem]=dict(alpha=alpha,E2_exact_Ha=e2,trace=trace,shape=list(ff.shape),
            global_projection_floor_Ha=lo,resources=[price],archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(alpha,e2,lo,price,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SHA,
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=recs,training_exact_continuous_Ha=continuous,
        target_truncation_rank=a.rank,target_truncation_residual_Ha=tail,training_iterations=int(opt.nit),
        objective_trace=cache),indent=2)+"\n")

if __name__=="__main__":
    main()
