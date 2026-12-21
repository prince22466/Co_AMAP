"""Optimize feasible added FeMoCo rays before fitting groups or coefficients."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr, solve_triangular, norm, eigh
from scipy.optimize import minimize, linear_sum_assignment
from quantized_pursuit import read_target, quantize
from teacher_union import global_projection_floor, word_e2
from shared_chart import refit

SEED="e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87"

def model(x,pair,V,Kc,D,mode,denom=1.):
    mag=np.linalg.norm(x,axis=1,keepdims=True)
    u=x/mag
    f=pair.feature(u)
    z=V.T@f.T
    Q,R=qr(z,mode="economic",check_finite=False)
    CQ=Kc@Q;DQ=D@Q
    small=Q.T@DQ
    if mode=="trace":
        eye=CQ+D@DQ
        val=-float(np.vdot(Q,eye))
        direction=-2*eye
    else:
        val=-float(np.vdot(Q,CQ)+np.vdot(small,small))
        direction=-2*CQ-4*DQ@small
    orth=(direction-Q@(Q.T@direction)).T
    # Invariant Grassmann objective: rotations within Q do not change loss.
    gz=solve_triangular(R,orth,lower=False,check_finite=False)
    gf=gz@V.T
    gx=2*np.einsum("bij,bj->bi",pair.unpack(gf),u,optimize=True)
    gx=(gx-u*np.sum(gx*u,axis=1,keepdims=True))/mag
    return val/denom,gx/denom

def exact_span(u,pair,V,C,D):
    z=V.T@pair.feature(u).T
    Q,R=qr(z,mode="economic",check_finite=False)
    x=C-Q@(Q.T@C)
    y=D-Q@((Q.T@D)@Q)@Q.T
    assert np.max(np.abs(Q.T@Q-np.eye(len(u))))<1.e-10
    return float(np.hypot(np.sqrt(2.)*norm(x),norm(y))),float(np.min(np.abs(np.diag(R))))

def two_blocks(rows,pair,V,C,D):
    z=pair.feature(rows)@V
    # Cover complementary molecular residual sectors in the two groups.
    feature=z@(2*C@C.T+D@D)
    feature/=np.maximum(np.linalg.norm(feature,axis=1,keepdims=True),1.e-16)
    norms=feature@feature.T
    j,k=np.unravel_index(np.argmin(np.abs(norms-np.eye(len(z)))),norms.shape)
    if j==k: j,k=0,len(z)//2
    cen=feature[[j,k]].copy()
    count=len(rows)//2
    for _ in range(6):
        cost=-np.abs(feature@cen.T)**2
        _,slots=linear_sum_assignment(np.repeat(cost,count,axis=1))
        group=slots//count
        dirs=[]
        for g in range(2):
            data=feature[group==g]
            G=data@data.T
            _,top=eigh(G,subset_by_index=(count-1,count-1),check_finite=False)
            mean=top[:,0]@data;dirs.append(mean/max(1.e-16,norm(mean)))
        cen=np.asarray(dirs)
    return np.argsort(group,kind="stable")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("s14",type=Path);ap.add_argument("seed",type=Path)
    ap.add_argument("pool",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--steps",type=int,default=80);ap.add_argument("--sweeps",type=int,default=3)
    ap.add_argument("--modes",nargs="+",default=["exact","trace"])
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(a.seed)==SEED
    pool=json.loads(a.pool.read_text());assert pool["seed_sha256"]==SEED
    H,basis,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=basis.n;r,b,c=w.shape
    from lattice_adam import forward
    awal=np.asarray(pool["arms"]["combined"]["extra_word_tables"],dtype=np.int64)[:2*b]
    assert len(awal)==2*b
    seed=forward(awal*np.pi/(1<<(bits-1)),edges,n)[0]
    f=basis.feature(u.reshape(-1,n))
    Q=qr(f.T,mode="full",check_finite=False)[0]
    A=Q[:,:len(f)];V=Q[:,len(f):]
    VH=V.T@H;C=VH@A;D=VH@V;D=(D+D.T)/2
    Kc=2*C@C.T
    denom=float(2*norm(C)**2+norm(D)**2)
    ori=exact_span(seed,basis,V,C,D)
    print("base physical append relaxation",ori,flush=True)
    final={}
    best=("untrained",awal,seed,ori)
    for mode in a.modes:
        assert mode in ("exact","trace")
        shape=seed.shape
        def fn(p):
            x=p.reshape(shape)
            f,g=model(x,basis,V,Kc,D,mode,denom)
            return f,g.ravel()
        p0=seed.ravel().copy()
        dr=np.random.default_rng(42).standard_normal(len(p0));dr/=norm(dr)
        e=.000003
        value,g=fn(p0)
        np.testing.assert_allclose((fn(p0+e*dr)[0]-fn(p0-e*dr)[0])/(2*e),g@dr,rtol=4.e-4,atol=5.e-9)
        history=[]
        def cb(q):
            if len(history)%10==0:
                val,_=fn(q);history.append(val)
                print(mode,"iter",len(history),val,flush=True)
            else:history.append(None)
        opt=minimize(fn,p0,method="L-BFGS-B",jac=True,callback=cb,options=dict(
            maxiter=a.steps,gtol=1.e-8,ftol=1.e-12,maxls=24,maxcor=14))
        cont=opt.x.reshape(shape);cont/=np.linalg.norm(cont,axis=1,keepdims=True)
        s_cont=exact_span(cont,basis,V,C,D)
        records=[]
        for alp in (.35,.65,.85,1.):
            m=(1-alp)*seed+alp*cont
            m/=np.linalg.norm(m,axis=1,keepdims=True)
            ww,uu=quantize(m,edges,bits)
            e=exact_span(uu,basis,V,C,D)
            records.append(dict(alpha=alp,exact_geometry_relaxed_floor_Ha=e[0],QR_min_diagonal=e[1]))
            if e[0]<best[3][0]:
                best=(mode,ww,uu,e)
        final[mode]=dict(training_iterations=int(opt.nit),continuous_relaxation_Ha=s_cont[0],
                         continuous_minimum_QR_diagonal=s_cont[1],rounded_controls=records)
        print(mode,final[mode],flush=True)
    frozen_w0=np.concatenate((w,np.zeros((2,b,c))),axis=0)
    matched={}
    for variant,words,uu in (("initial",awal,seed),("trained",best[1],best[2])):
        for assignment in ("contiguous","balanced"):
            jj=np.arange(2*b) if assignment=="contiguous" else two_blocks(uu,basis,V,C,D)
            z=np.concatenate((u,uu[jj].reshape(2,b,n)),axis=0)
            fit,trace=refit(H,basis,z,frozen_w0,a.sweeps)
            tab=np.concatenate((d["actual"],words[jj]))
            exact=word_e2(fit,z,tab,edges,bits)
            assert abs(exact-trace[-1])<2.e-8
            tag=variant+"-"+assignment
            path=a.out/(tag+".npz")
            np.savez_compressed(path,u=z,w=fit,tree_edges=edges,bits=bits,actual=tab,words=tab[n:].reshape(r+2,b,n-1))
            matched[tag]=dict(E2_exact_Ha=exact,trace=trace,shape=list(fit.shape),
                              archive_sha256=digest(path))
            print(tag,matched[tag],flush=True)
    out=dict(seed_sha256=SEED,pool_sha256=digest(a.pool),
        initial_physical_append_floor_Ha=ori[0],chosen_optimized_floor_Ha=best[3][0],
        optimizer=final,shape_arms=matched,scope="FeMoCo word-only fit; no cost or full verification yet.")
    (a.out/"receipt.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
