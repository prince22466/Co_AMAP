"""Exact-word local optimization of a fixed-FeMoCo DFTHC diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from quantized_pursuit import PairBasis, fit_block, quantize, read_target


def chart(angles, edges, n, tape=False):
    """Apply the chart; optionally retain the two post-rotation coordinates."""
    u=np.zeros((len(angles),n))
    u[:,0]=1.
    cs,sn=np.cos(angles),np.sin(angles)
    history=np.empty((*angles.shape,2)) if tape else None
    for k,(p,q) in enumerate(edges):
        a,b=u[:,p].copy(),u[:,q].copy()
        u[:,p]=a*cs[:,k]-b*sn[:,k]
        u[:,q]=a*sn[:,k]+b*cs[:,k]
        if tape:
            history[:,k,0]=u[:,p]
            history[:,k,1]=u[:,q]
    return u, (history,cs,sn) if tape else None


def chart_adjoint(grad, edges, tape):
    history,cs,sn=tape
    result=np.empty_like(cs)
    g=grad.copy()
    for k in range(len(edges)-1,-1,-1):
        p,q=edges[k]
        a,b=g[:,p].copy(),g[:,q].copy()
        result[:,k]=-a*history[:,k,1]+b*history[:,k,0]
        g[:,p]=a*cs[:,k]+b*sn[:,k]
        g[:,q]=-a*sn[:,k]+b*cs[:,k]
    return result


def group_value_gradient(angles,pair,edges,w,m,tape=True):
    u,t=chart(angles,edges,pair.n,tape)
    f=pair.feature(u)
    x=w.T@f
    # Compute group-dependent terms only; the fixed norm of m cancels.
    xx=x@x.T
    xm=x@m
    value=float(np.square(xx).sum()-2.*np.sum(xm*x))
    if not tape:
        return value
    df=4.*w@(xx@x-xm)
    du=2.*np.einsum("bij,bj->bi",pair.unpack(df),u,optimize=True)
    return value,chart_adjoint(du,edges,t)


def exact_loss(m,pair,u,w):
    x=np.einsum("rbc,rbk->rck",w,pair.feature(u),optimize=True)
    x=x.reshape(-1,x.shape[-1])
    return float(np.linalg.norm(m-x.T@x))


def polish(m,pair,edges,bits,words,u,w,sweeps):
    unit=np.pi/(1<<(bits-1))
    modulus=1<<bits
    words,u,w=words.copy(),u.copy(),w.copy()
    x=w.transpose(0,2,1)@pair.feature(u)
    trace=[{"sweep":-1,"e2_ha":exact_loss(m,pair,u,w)}]
    residual=m.copy()
    for row in x:
        residual-=row.T@row
    for sweep in range(sweeps):
        accepted={}
        for r in range(len(words)):
            residual+=x[r].T@x[r]
            gain,best_w,best_x=fit_block(residual,pair.feature(u[r]),w.shape[2])
            best_word,best_u=words[r],u[r]
            name="refit_only"
            if sweep>=0:
                _,grad=group_value_gradient(words[r]*unit,pair,edges,best_w,residual)
                proposals={}
                if np.any(grad):
                    for step in (1,2,4,8):
                        proposals[f"joint_{step}"]=np.rint(-step*grad/np.max(np.abs(grad))).astype(np.int64)
                    row=np.arange(len(grad))
                    arg=np.argmax(np.abs(grad),axis=1)
                    per_row=np.zeros_like(words[r])
                    per_row[row,arg]=-np.sign(grad[row,arg]).astype(np.int64)
                    proposals["per_row_1"]=per_row
                    best=np.unravel_index(np.argmax(np.abs(grad)),grad.shape)
                    single=np.zeros_like(words[r])
                    single[best]=-int(np.sign(grad[best]))
                    proposals["single_1"]=single
                for label,delta in proposals.items():
                    new_word=(words[r]+delta)%modulus
                    new_u,_=chart(new_word*unit,edges,pair.n)
                    new_gain,new_w,new_x=fit_block(residual,pair.feature(new_u),w.shape[2])
                    if new_gain>gain+1e-12:
                        gain,best_w,best_x=new_gain,new_w,new_x
                        best_word,best_u=new_word,new_u
                        name=label
            # The SVD truncation is a conditioning guard, not a proof of
            # local improvement over old W, so compare actual exact loss.
            old_gain=2*np.sum((x[r]@residual)*x[r])-np.square(x[r]@x[r].T).sum()
            if gain+1e-10<old_gain:
                best_x=x[r]
                name="keep_conditioning_guard"
            else:
                words[r],u[r],w[r]=best_word,best_u,best_w
                x[r].fill(0.)
                x[r,:len(best_x)]=best_x
            residual-=best_x.T@best_x
            accepted[name]=accepted.get(name,0)+1
        e2=float(np.linalg.norm(residual))
        np.testing.assert_allclose(e2,exact_loss(m,pair,u,w),atol=5e-10,rtol=5e-10)
        if e2>trace[-1]["e2_ha"]+1e-9:
            raise ArithmeticError("A sweep increased exact loss")
        item={"sweep":sweep,"e2_ha":e2,"accepted":accepted}
        trace.append(item)
        print(json.dumps(item),flush=True)
    return words,u,w,trace


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    rng=np.random.default_rng(7446)
    pair=PairBasis(4)
    edges=np.array([[0,1],[0,2],[1,3]],np.int64)
    t=rng.standard_normal((10,10)); m=t@t.T
    angles=rng.standard_normal((5,3))
    w=rng.standard_normal((5,3))
    _,g=group_value_gradient(angles,pair,edges,w,m)
    d=rng.standard_normal(angles.shape)
    h=1e-6
    v=group_value_gradient(angles+h*d,pair,edges,w,m,tape=False)
    z=group_value_gradient(angles-h*d,pair,edges,w,m,tape=False)
    np.testing.assert_allclose((v-z)/(2*h),np.sum(g*d),atol=2e-7,rtol=1e-7)
    words=np.rint(angles*128/np.pi).astype(np.int64)%256
    u,_=chart(words*np.pi/128,edges,pair.n)
    word2,u2=quantize(u,edges,8)
    np.testing.assert_allclose(u2,u,atol=1e-14)
    out=polish(m,pair,edges,8,words[None],u[None],w[None],3)
    zero=polish(np.zeros_like(m),pair,edges,8,words[None],u[None],w[None],1)
    np.testing.assert_allclose(zero[-1][-1]["e2_ha"],0.,atol=1e-12)
    if out[-1][-1]["e2_ha"]>=out[-1][0]["e2_ha"]:
        raise ArithmeticError("Expected this fixture to improve")
    print("Givens directional derivative, exact-word chart, monotonic fit passed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--seed",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--bits",type=int,required=False,default=8)
    parser.add_argument("--sweeps",type=int,default=6)
    parser.add_argument("--test",action="store_true")
    args=parser.parse_args()
    if args.test:
        return check()
    if any(v is None for v in (args.source,args.seed,args.out)):
        parser.error("--source, --seed, and --out are required outside --test")
    if min(args.bits,args.sweeps)<1:
        parser.error("Precision and sweeps must be positive")
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    t,pair,edges=read_target(args.source)
    with np.load(args.seed,allow_pickle=False) as archive:
        if "words" in archive:
            if not np.array_equal(edges,archive["tree_edges"]) or args.bits!=int(archive["bits"]):
                raise ValueError("Existing exact words do not match requested chart")
            words,u,w=archive["words"],archive["u"],archive["w"]
            u2,_=chart(words.reshape(-1,words.shape[-1])*np.pi/(1<<(args.bits-1)),edges,pair.n)
            np.testing.assert_allclose(u,u2.reshape(u.shape),atol=5e-14)
            cont=None
        else:
            u,w=archive["U"],archive["W"]
            cont=exact_loss(t,pair,u,w)
            words,u2=quantize(u.reshape(-1,u.shape[-1]),edges,args.bits)
            u=u2.reshape(u.shape)
            words=words.reshape(*u.shape[:2],-1)
    words,u,w,trace=polish(t,pair,edges,args.bits,words,u,w,args.sweeps)
    artifact=args.out/"diagnostic_seed.npz"
    np.savez_compressed(artifact,u=u,w=w,bits=args.bits,words=words,tree_edges=edges)
    d={"scope":"Two-body diagnostic only. Direct fixed shifted Gram error, not a submission or verifier pass.",
       "shape":[*u.shape[:2],w.shape[2]],"bits":args.bits,"e2_ha":trace[-1]["e2_ha"],
       "e2_limit_ha":.020,"seconds":time.monotonic()-start,"source_npz_sha256":sha(args.source),
       "fit_seed_sha256":sha(args.seed),"diagnostic_npz_sha256":sha(artifact),
       "continuous_seed_e2_ha":cont,"trajectory":trace,
       "method":"Exact-word Gauss-Seidel. Gradient through Givens rotates proposals by integer lattice steps; rank-capped PSD coefficient fit chooses each accepted update at exact chemistry residual."}
    (args.out/"receipt.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in d.items() if k!="trajectory"}),flush=True)


if __name__=="__main__":
    main()

