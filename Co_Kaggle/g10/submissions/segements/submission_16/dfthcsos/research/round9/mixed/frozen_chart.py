"""Fixed FeMoCo: smooth weight/fine-column GD without changing frozen coarse angles."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from compact_integer import chart, chart_adjoint, exact_loss
from packed_fit import Objective, Pairs
from quantized_pursuit import read_target
from mixed_continue import sha, UNIT

def setup(h,pair,e,w0,a0,free,rank):
    eig,v=eigh(h,subset_by_index=(len(h)-rank,len(h)-1),driver="evr")
    obj=Objective(Pairs(pair.n),None,active=(eig,v))
    size=w0.size
    def unpack(z,taped=False):
        w=z[:size].reshape(w0.shape)
        a=a0.copy(); a[...,free]=z[size:].reshape(*a.shape[:-1],len(free))
        u,t=chart(a.reshape(-1,a.shape[-1]),e,pair.n,taped)
        return w,a,u.reshape(*a.shape[:-1],pair.n),t
    def fun(z):
        w,a,u,t=unpack(z,True)
        val,dw,du=obj.vals(w,u)
        da=chart_adjoint(du.reshape(-1,pair.n),e,t).reshape(a.shape)
        return val,np.concatenate([dw.ravel(),da[...,free].ravel()])
    initial=np.r_[w0.ravel(),a0[...,free].ravel()]
    return initial,unpack,fun

def test():
    rng=np.random.default_rng(551)
    pair=Pairs(4)
    h=rng.normal(size=(10,10)); h=h@h.T
    e=np.array([[0,1],[0,2],[1,3]],np.int64)
    w0=rng.normal(size=(2,3,2));a0=rng.normal(size=(2,3,3))
    z,unpack,fun=setup(h,pair,e,w0,a0,np.array([0,2]),6)
    d=rng.normal(size=len(z)); eps=1e-6
    _,gr=fun(z)
    np.testing.assert_allclose((fun(z+eps*d)[0]-fun(z-eps*d)[0])/(2*eps),gr@d,rtol=5e-8,atol=2e-7)
    np.testing.assert_equal(unpack(z+d)[1][...,1],a0[...,1])
    print("Projected pair objective chart derivative and immutable coarse column pass.")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path);a.add_argument("--early",type=Path)
    a.add_argument("--early-receipt",type=Path);a.add_argument("--out",type=Path)
    a.add_argument("--rank",type=int,default=440);a.add_argument("--steps",type=int,default=180)
    a.add_argument("--test",action="store_true")
    x=a.parse_args()
    if x.test:return test()
    t,pair,e=read_target(x.source)
    cfg=json.loads(x.early_receipt.read_text())
    idx=np.asarray(cfg["coarse_columns"],dtype=int);free=np.setdiff1d(np.arange(len(e)),idx)
    assert sha(x.early)==cfg["archive_sha256"]
    with np.load(x.early,allow_pickle=False) as d:
        np.testing.assert_equal(e,d["tree_edges"])
        w,a0=d["w"],d["words"]*UNIT
    z,unpack,fun=setup(t,pair,e,w,a0,free,x.rank)
    history=[];step=0; start=time.perf_counter()
    def log(z):
        w,a,u,_=unpack(z)
        np.testing.assert_equal(a[...,idx],a0[...,idx])
        rec={"step":step,"E2":exact_loss(t,pair,u,w),"seconds":time.perf_counter()-start}
        history.append(rec);print(json.dumps(rec),flush=True)
    def progress(z):
        nonlocal step
        step+=1
        if step%20==0:log(z)
    log(z)
    res=minimize(fun,z,jac=True,method="L-BFGS-B",callback=progress,
                 options={"maxiter":x.steps,"maxls":45,"maxcor":10,"ftol":1e-16,"gtol":1e-13})
    if history[-1]["step"]!=step:log(res.x)
    w,a,u,_=unpack(res.x)
    paths=x.out.with_suffix(".npz")
    np.savez_compressed(paths,U=u,W=w,angles=a)
    x.out.write_text(json.dumps({"mode":cfg["mode"],"coarse_columns":idx.tolist(),
                  "projected_rank":x.rank,"history":history,"solver":str(res.message),
                  "early_sha256":sha(x.early),"proposal_sha256":sha(paths)},indent=2)+"\n")

if __name__=="__main__":
    main()
