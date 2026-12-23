"""Fit real, rank-limited, within-group FeMoCo chemistry from R06 orbitals.

The signed mode is a relaxation: actual DFTHC requires positive-semidefinite
covariance in each group. This program never quantizes or constructs circuits.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize


def pack_orbitals(rows, p, q, scale):
    return rows[..., p]*rows[..., q]*scale


def orthonormalize_groups(projectors):
    gram = projectors @ projectors.transpose(0, 2, 1)
    eigenvalues, vectors = np.linalg.eigh(gram)
    if np.min(eigenvalues) < 1e-12:
        raise ValueError("the starting group projector rows are dependent")
    inverse_sqrt = (vectors / np.sqrt(eigenvalues[:,None,:])) @ vectors.transpose(0,2,1)
    return inverse_sqrt, inverse_sqrt @ projectors


def signed_project(matrix, width, allow_signed):
    """Best rank-width Frobenius approximation in a whitened single group."""
    ev, v = eigh(matrix, check_finite=False)
    if allow_signed:
        ids = np.argsort(abs(ev),kind="stable")[-width:]
        ev = ev[ids]
    else:
        ids = np.arange(len(ev)-width,len(ev))
        ev = np.maximum(0.,ev[ids])
    return v[:,ids]*np.sqrt(abs(ev)), np.where(ev<0.,-1.,1.)


def direct_e2(x, signs, target):
    """Direct full packed ERI reconstruction, independent of fast objective."""
    flat = x.reshape(-1,x.shape[-1])
    residual = flat.T @ (signs.ravel()[:,None]*flat) - target
    return float(np.linalg.norm(residual))


def project_initial(target, frames, width, sweeps, allow_signed):
    """Coordinate projection of the true within-group residual; no cross-group weights."""
    r,b,d = frames.shape
    u = frames.reshape(r*b,d)
    cross = (u @ u.T).reshape(r,b,r,b).transpose(0,2,1,3)
    residual = (frames @ target) @ frames.transpose(0,2,1)
    local = np.zeros((r,b,b))
    weights = np.zeros((r,b,width))
    signs = np.ones((r,width))
    trace = []
    for k in range(sweeps):
        for i in range(r):
            weights[i], signs[i] = signed_project(residual[i],width,allow_signed)
            new = (weights[i]*signs[i]) @ weights[i].T
            delta = new-local[i]
            local[i] = new
            for j in range(r):
                if i!=j:
                    residual[j] -= cross[j,i] @ delta @ cross[j,i].T
        if k+1 in (1,5,10,sweeps):
            loss = direct_e2(weights.transpose(0,2,1) @ frames,signs,target)
            trace.append({"sweeps":k+1,"full_e2_ha":loss,"negative_channels":int(np.sum(signs<0))})
            print("fixed orbitals",trace[-1],flush=True)
    return weights, signs, trace


class Model:
    def __init__(self,target,preconditioner,signs,n,p,q,scale):
        self.target=target
        self.n=n
        self.p=p
        self.q=q
        self.scale=scale
        self.s = signs
        self.frame_map = preconditioner
        self.r,self.b,_=preconditioner.shape
        self.c=signs.shape[1]
        self.u_size=self.r*self.b*n
        self.target_sq=np.einsum("ij,ij->",target,target)

    def decode(self,flat):
        u_raw=flat[:self.u_size].reshape(self.r,self.b,self.n)
        w=flat[self.u_size:].reshape(self.r,self.b,self.c)
        norm=np.linalg.norm(u_raw,axis=2,keepdims=True)
        if np.min(norm)<1e-14:
            raise ValueError("some orbitals became zero")
        u=u_raw/norm
        a=pack_orbitals(u,self.p,self.q,self.scale)
        conditioned=self.frame_map @ a
        x=w.transpose(0,2,1) @ conditioned
        return u,norm,w,conditioned,x

    def objective(self,flat):
        u,norm,w,conditioned,x = self.decode(flat)
        y=x.reshape(self.r*self.c,-1)
        s=self.s.ravel()
        signed_y=s[:,None]*y
        gram=y @ y.T
        yt=y @ self.target
        ycov=np.einsum("ij,i,j->",gram**2,s,s)
        cross=np.einsum("ij,ij->",signed_y,yt)
        loss_sq=self.target_sq+ycov-2*cross
        dx=(4*s[:,None]*(gram @ signed_y-yt)).reshape(x.shape)
        dw=conditioned @ dx.transpose(0,2,1)
        da=self.frame_map.transpose(0,2,1) @ (w @ dx)
        dm=np.empty((self.r,self.b,self.n,self.n))
        dm[...,self.p,self.q]=dm[...,self.q,self.p]=da/self.scale
        du=2*np.einsum("rbpq,rbq->rbp",dm,u)
        du=(du-np.sum(du*u,axis=2,keepdims=True)*u)/norm
        return float(loss_sq), np.r_[du.ravel(),dw.ravel()]

    def achieved(self,flat):
        return direct_e2(self.decode(flat)[-1],self.s,self.target)


def check_grad(model,flat,seed=20261222):
    rng=np.random.default_rng(seed)
    obj,g=model.objective(flat)
    probes=[]
    for name,i,j in [("orbital",0,model.u_size),("coefficient",model.u_size,len(flat))]:
        for _ in range(2):
            v=rng.normal(size=j-i)
            v/=np.linalg.norm(v)
            e=np.zeros_like(flat)
            e[i:j]=v
            delta=1e-6
            expected=(model.objective(flat+delta*e)[0]-model.objective(flat-delta*e)[0])/(2*delta)
            calculated=float(v @ g[i:j])
            diff=abs(expected-calculated)
            probes.append({"block":name,"finite_difference":expected,"analytic":calculated,"abs_diff":diff})
            if diff>3e-6:
                raise RuntimeError(f"gradient check failed: {probes[-1]}")
    return {"loss_sqr":obj,"probes":probes}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True,help="existing FeMoCo NPZ used only for reference inputs")
    parser.add_argument("--orbitals",type=Path,required=True,help="real start from R06 span_optimize.py")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("signed","psd"),default="signed")
    parser.add_argument("--sweeps",type=int,default=20)
    parser.add_argument("--iterations",type=int,default=250)
    parser.add_argument("--every",type=int,default=25)
    parser.add_argument("--save-local-fit",type=Path,help="optional scratch output only, not a submission")
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    if min(args.sweeps,args.iterations,args.every)<1:
        parser.error("sweeps, iterations, and every must be positive")
    sys.path.insert(0,str(args.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    data=load_inputs(args.input)
    n=data.num_orbitals
    if n!=76:
        raise ValueError("must use 76-orbital FeMoCo data")
    r,b,c=18,63,23
    u=np.load(args.orbitals,allow_pickle=False)
    if u.shape!=(r,b,n) or not np.all(np.isfinite(u)):
        raise ValueError(f"expected scratch real orbitals of shape {(r,b,n)}")
    u=u/np.linalg.norm(u,axis=2,keepdims=True)
    p,q=np.tril_indices(n)
    scale=np.where(p==q,1.,np.sqrt(2.))
    target=data.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*scale[:,None]*scale[None,:]
    I,S=(p==q).astype(float),data.S[p,q]*scale
    target+=.5*(np.outer(I,S)+np.outer(S,I))
    K,frames=orthonormalize_groups(pack_orbitals(u,p,q,scale))
    w,s,trace=project_initial(target,frames,c,args.sweeps,args.mode=="signed")
    x=np.r_[u.ravel(),w.ravel()]
    model=Model(target,K,s,n,p,q,scale)
    gradient=check_grad(model,x)
    result={"shape":[r,b,c],"mode":args.mode,"negative_channels":int(np.sum(s<0)),
            "target_source":"packaged hash-checked FeMoCo reference and fixed shift",
            "fixed_R06_original_groups_lower_bound_ha":0.06449105339446806,
            "threshold_ha":.02,"fixed_rank23_projection_sweeps":trace,
            "gradient_check":gradient,"joint_training":[]}
    started=time.monotonic()
    count=0
    best=np.inf
    def checkpoint(vec,it):
        nonlocal best
        achieved=model.achieved(vec)
        fast,grad=model.objective(vec)
        if abs(achieved**2-fast)>3e-8:
            raise RuntimeError("fast objective and independent direct E2 disagree")
        row={"iteration":it,"full_grouped_e2_ha":achieved,"fast_squared_loss":fast,
             "orbitals_gradient_l2":float(np.linalg.norm(grad[:model.u_size])),
             "weights_gradient_l2":float(np.linalg.norm(grad[model.u_size:])),
             "elapsed_seconds":time.monotonic()-started}
        result["joint_training"].append(row)
        if achieved<best:
            best=achieved
            if args.save_local_fit is not None:
                orbitals,_,ww,_,_=model.decode(vec)
                np.savez(args.save_local_fit,orbitals=orbitals,
                         coefficients=model.frame_map.transpose(0,2,1)@ww,signs=s)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        print("joint",row,flush=True)
    checkpoint(x,0)
    def callback(vec):
        nonlocal count
        count+=1
        if count in (5,10) or count%args.every==0:
            checkpoint(vec,count)
    end=minimize(model.objective,x,method="L-BFGS-B",jac=True,callback=callback,
                 options={"maxiter":args.iterations,"maxcor":12,"ftol":1e-14,
                          "gtol":1e-10,"maxls":25})
    if result["joint_training"][-1]["iteration"]!=end.nit:
        checkpoint(end.x,end.nit)
    result["best_achieved_full_grouped_e2_ha"]=best
    result["solver"]={"status":int(end.status),"message":str(end.message),
                      "iterations":int(end.nit),"evaluations":int(end.nfev)}
    args.output.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
