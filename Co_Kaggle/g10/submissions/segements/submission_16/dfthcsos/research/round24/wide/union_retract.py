"""One fixed-FeMoCo continuous retraction sweep, followed by exact word refits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, costs, word_e2, sha


def retraction(orbit,weight,pair,res):
    """Manifold-local parameterization: normalize rows; train angles and weights jointly."""
    rows,n=orbit.shape
    c=weight.shape[1]

    def fg(theta):
        u=theta[:rows*n].reshape(rows,n)
        ww=theta[rows*n:].reshape(rows,c)
        norm=np.linalg.norm(u,axis=1,keepdims=True)
        a=u/norm
        ff=pair.feature(a); ch=ww.T@ff
        xx=ch@ch.T; xr=ch@res
        val=np.vdot(xx,xx)-2*np.vdot(xr,ch)
        jac=4.*(xx@ch-xr)
        dw=ff@jac.T
        du=2*np.einsum("bij,bj->bi",pair.unpack(ww@jac),a,optimize=True)
        du=(du-a*np.sum(a*du,axis=1,keepdims=True))/norm
        return float(val),np.concatenate((du.ravel(),dw.ravel()))

    return np.concatenate((orbit.ravel(),weight.ravel())),fg


def merit(z,res):
    return float(2*np.vdot(z@res,z)-np.square(z@z.T).sum())


def sweep(t,pair,u,w,tree,bits,steps):
    xx=w.transpose(0,2,1)@pair.feature(u)
    e=t-xx.reshape(-1,xx.shape[-1]).T@xx.reshape(-1,xx.shape[-1])
    cu,cw=u.copy(),w.copy()
    wu,ww=u.copy(),w.copy()
    n=pair.n
    history=[]
    # Groups are sorted by descending fit mass once, not adaptively selected.
    order=np.argsort(np.linalg.norm(xx@xx.transpose(0,2,1),axis=(1,2)))[::-1]
    for g in order:
        e+=xx[g].T@xx[g]
        win,wr,xr=fit_block(e,pair.feature(cu[g]),w.shape[2])
        old_merit=merit(xx[g],e)
        if win<old_merit-1e-10:
            wr,xr=cw[g].copy(),xx[g].copy()
        p,fg=retraction(cu[g],wr,pair,e)
        sol=minimize(fg,p,method="L-BFGS-B",jac=True,
                     options={"maxiter":steps,"maxls":20,"ftol":1e-13,"gtol":1e-8})
        raw=sol.x[:len(cu[g])*n].reshape(-1,n)
        raw/=np.linalg.norm(raw,axis=1,keepdims=True)
        # Exact closed-form comparison after changing physical rows.
        gain,fit,x=fit_block(e,pair.feature(raw),w.shape[2])
        if gain>merit(xr,e)+1e-12:
            cu[g],cw[g],chosen=raw,fit,x
        else:
            cw[g],chosen=wr,xr
        xx[g].fill(0.); xx[g,:len(chosen)]=chosen
        e-=xx[g].T@xx[g]
        history.append({"group":int(g),"E2_Ha":float(np.linalg.norm(e)),
                        "continuous_iterations":int(sol.nit)})
    quant,dec=quantize(cu.reshape(-1,n),tree,bits)
    return quant.reshape(*u.shape[:2],-1),dec.reshape(u.shape),history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=15);p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args()
    t,pair,tree=read_target(a.s14)
    d=np.load(a.seed,allow_pickle=False)
    tree=d["tree_edges"]; u,w=d["u"],d["w"]
    bits=int(d["bits"]); one=d["actual"][:pair.n]
    words,updated,trace=sweep(t,pair,u,w,tree,bits,a.steps)
    print("L-BFGS continuous terminal",trace[-1],flush=True)

    def refit(v,seed):
        f=pair.feature(v)
        w0=seed.copy()
        x=w0.transpose(0,2,1)@f
        e=t-x.reshape(-1,x.shape[-1]).T@x.reshape(-1,x.shape[-1])
        seq=[float(np.linalg.norm(e))]
        order=np.arange(len(v))
        for k in range(a.sweeps):
            for g in order if k%2==0 else order[::-1]:
                e+=x[g].T@x[g]
                val,w1,x1=fit_block(e,f[g],w.shape[2])
                if val>merit(x[g],e)+1e-12:
                    w0[g]=w1
                    x[g].fill(0.); x[g,:len(x1)]=x1
                e-=x[g].T@x[g]
            seq.append(float(np.linalg.norm(e)))
        return w0,seq

    control,ctrl=refit(u,w)
    a.out.mkdir(parents=True,exist_ok=False)
    actual=np.concatenate((one,words.reshape(-1,len(tree))))
    joined,new=refit(updated,w)
    e2=word_e2(joined,updated,actual,tree,bits)
    ec=word_e2(control,u,d["actual"],tree,bits)
    np.testing.assert_allclose([e2,ec],[new[-1],ctrl[-1]],atol=2e-8,rtol=0.)
    floor=global_projection_floor(t,pair.feature(updated))
    dst=a.out/"nonlinear.npz"
    np.savez_compressed(dst,bits=bits,actual=actual,u=updated,w=joined,words=words,tree_edges=tree)
    result=dict(source_teacher_sha256=sha(a.seed),s14_sha256=sha(a.s14),scope="FeMoCo word-only fit",
                arms={"nonlinear":{"archive_sha256":sha(dst),"shape":w.shape,
                        "matched_word_refit":a.sweeps,"continuous_nonlinear_trace":trace,
                        "exact_word_trace":new,"control_exact_word_trace":ctrl,
                        "E2_exact_Ha":e2,"control_E2_exact_Ha":ec,
                        "global_projection_lb_words_Ha":floor}})
    path=a.out/"receipt.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print("word E2",e2,"frozen",ec,"new fixed global span floor",floor,flush=True)
    result["arms"]["nonlinear"]["resources"]=costs(actual,w.shape,bits)[:8]
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(result["arms"]["nonlinear"]["resources"][0],flush=True)

if __name__=="__main__":
    main()
