"""Matched joint FeMoCo fit with diagonal-linked emphasis; two-body diagnostic only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from packed_fit import Pairs, Objective
from dfthcsos.scoreinfra.reference import check_fcidump, load_reference, load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower

class WeightedPairs:
    """Feature scaling S: optimize ||S (X.T X - H) S||_F."""
    def __init__(self, p, emphasis):
        self.p = p
        self.scale = np.where(p.i == p.j, np.sqrt(emphasis), 1.)
    def projects(self, u):
        return self.p.projects(u) * self.scale
    def unfold(self, grad):
        return self.p.unfold(grad * self.scale)

def fit(h, p, x0, shape, steps, emphasis, rank):
    r,b,c=shape
    sw=(r,b,c)
    su=(r,b,p.n)
    nw=np.prod(sw)
    def split(x):
        return x[:nw].reshape(sw),x[nw:].reshape(su)
    wp=WeightedPairs(p,emphasis)
    hs=h * wp.scale[:,None] * wp.scale
    eig,v=eigh(hs,subset_by_index=(len(h)-rank,len(h)-1),driver="evr",check_finite=False)
    obj=Objective(wp,None,(eig,v))
    def fun(x):
        value,dw,du=obj.vals(*split(x))
        return value,np.r_[dw.ravel(),du.ravel()]
    def score(x):
        w,u=split(x)
        u=u/np.linalg.norm(u,axis=-1,keepdims=True)
        a=(w.swapaxes(-1,-2)@p.projects(u)).reshape(r*c,-1)
        error=a.T@a-h
        d=p.i==p.j
        e2=np.square(error).sum()
        dd=np.square(error[np.ix_(d,d)]).sum()
        dx=2*np.square(error[np.ix_(d,~d)]).sum()
        return dict(e2_ha=float(np.sqrt(e2)),dd_sq=float(dd),dx_sq=float(dx),xx_sq=float(e2-dd-dx))
    history=[dict(stage_step=0,**score(x0))]
    count=0
    def cb(x):
        nonlocal count
        count+=1
        if count%25==0:
            row=dict(stage_step=count,**score(x))
            history.append(row); print(json.dumps(row),flush=True)
    opt=minimize(fun,x0,method="L-BFGS-B",jac=True,callback=cb,
                 options={"maxiter":steps,"maxls":45,"maxcor":10,"ftol":1.e-16,"gtol":1.e-13})
    final=dict(stage_step=count,**score(opt.x))
    if history[-1]["stage_step"]!=count: history.append(final)
    print(json.dumps(dict(emphasis=emphasis,nfev=opt.nfev,**final)),flush=True)
    return opt.x,dict(emphasis=emphasis,nfev=opt.nfev,steps=count,history=history),split

def selftest():
    rng=np.random.default_rng(16)
    p=Pairs(6); f=rng.normal(size=(8,len(p.s))); h=f.T@f
    w=rng.normal(size=(2,4,3)); u=rng.normal(size=(2,4,6))
    wp=WeightedPairs(p,2.)
    obj=Objective(wp,h*wp.scale[:,None]*wp.scale)
    v,dw,du=obj.vals(w,u)
    wn=rng.normal(size=w.shape); un=rng.normal(size=u.shape)
    d=1e-6
    numerical=(obj.vals(w+d*wn,u+d*un,False)-obj.vals(w-d*wn,u-d*un,False))/(2*d)
    np.testing.assert_allclose(numerical,(dw*wn).sum()+(du*un).sum(),atol=2e-6,rtol=1e-7)
    a=(w.swapaxes(-1,-2)@p.projects(u/np.linalg.norm(u,axis=-1,keepdims=True))).reshape(6,-1)
    np.testing.assert_allclose(v,np.square((a.T@a-h)*wp.scale[:,None]*wp.scale).sum()/4)
    print("weighted analytic directional gradient and dense objective passed")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("init",type=Path,nargs="?")
    a.add_argument("out",type=Path,nargs="?")
    a.add_argument("--weights",type=float,nargs="+",default=[2.,1.])
    a.add_argument("--rank",type=int,default=440)
    a.add_argument("--steps",type=int,default=90)
    a.add_argument("--selftest",action="store_true")
    args=a.parse_args()
    if args.selftest: selftest(); return
    if not args.init or not args.out or args.out.exists(): a.error("supply existing input and new output directory")
    args.out.mkdir()
    with np.load(args.init,allow_pickle=False) as d:
        w,u=d["w"],d["u"]
    ref=load_reference(check_fcidump()); p=Pairs(ref["orbitals"])
    shifts=load_fixed_shifts()
    h=p.operator(ref["tei"],symmetric_from_lower(shifts["Hsym_lower"],p.n)); del ref
    t=np.r_[w.ravel(),u.ravel()]
    shape=list(w.shape)
    rows=[]
    for i,emphasis in enumerate(args.weights,1):
        t,row,split=fit(h,p,t,shape,args.steps,emphasis,args.rank)
        rows.append(row)
        w,u=split(t)
        np.savez_compressed(args.out/f"stage{i}.npz",U=u/np.linalg.norm(u,axis=-1,keepdims=True),W=w)
    out={"scope":"original fixed FeMoCo two-body diagnostic; no score or circuit",
         "shape":shape,"rank":args.rank,"source_sha256":hashlib.sha256(args.init.read_bytes()).hexdigest(),"stages":rows}
    (args.out/"continuous.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__": main()
