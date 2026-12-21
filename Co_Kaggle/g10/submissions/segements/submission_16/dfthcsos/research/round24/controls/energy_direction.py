"""Refit fixed FeMoCo group coefficients with matched energy-direction weights.

Each arm still fits the original molecular target. The optional penalty weights
one of its true contraction errors and changes no organizer metric.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from dfthcsos.verify import load_inputs, evaluate_words
from quantized_pursuit import read_target


def sym(a):
    return .5*(a+a.T)


def fit(target, features, weights, v, rho, sweeps):
    r,b,c=weights.shape
    bases=[]
    for a in features:
        u,s,q=np.linalg.svd(a,full_matrices=False)
        good=s>2.e-10*s[0]
        bases.append((u[:,good],s[good],q[good]))
    qr=[a[2] for a in bases]
    size=np.cumsum([0]+[len(q) for q in qr])
    sl=[slice(a,b) for a,b in zip(size[:-1],size[1:])]
    q=np.concatenate(qr,axis=0)
    overlaps=q@q.T
    h=(q@target)@q.T
    z=np.zeros((r*c,len(q)))
    for i,(u,s,_) in enumerate(bases):
        z[i*c:(i+1)*c,sl[i]]=(s[:,None]*(u.T@weights[i])).T
    compressed=q@v
    vv=[compressed[s] for s in sl]
    target_dir=float(v@target@v)
    constant=float(np.vdot(target,target))
    def quantities():
        a=z@overlaps; b=z@compressed
        fro=constant-2.*np.sum(z*(z@h))+norm(a@z.T)**2
        diff=float(b@b)-target_dir
        return float(np.sqrt(max(0.,fro))),diff,float(fro+rho*diff**2)
    trace=[quantities()]
    for sweep in range(sweeps):
        for i in range(r) if sweep%2==0 else reversed(range(r)):
            s=sl[i]; co=slice(i*c,(i+1)*c)
            old=z[co,s].T
            xx=z@overlaps[:,s]
            nom=old@old.T
            d=xx.T@xx-h[s,s]
            if rho:
                y=z@compressed
                dd=float(y@y)-target_dir
                p=np.outer(vv[i],vv[i])
                gamma=1.+rho*np.vdot(p,p)
                trial=nom-(d+rho*dd*p)/gamma
            else:
                trial=nom-d
            eig,u=eigh(sym(trial),subset_by_index=(max(0,len(trial)-c),len(trial)-1),
                       check_finite=False)
            ff=u*np.sqrt(np.maximum(eig,0.))
            z[co,s]=0.
            z[i*c:i*c+len(eig),s]=ff.T
        trace.append(quantities())
    assert np.max(np.diff([p[2] for p in trace]),initial=0.)<2.e-8
    fit=np.empty_like(weights)
    for i,(u,s,_) in enumerate(bases):
        fit[i]=(u/s)@z[i*c:(i+1)*c,sl[i]].T
    return fit,trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path)
    p.add_argument("native_shift",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=5)
    a=p.parse_args();a.out.mkdir(exist_ok=True)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.archive,allow_pickle=False)); ww=d["w"]; u=d["u"]; edges=d["tree_edges"]
    n=len(t); f=pair.feature(u)
    params=dict(U=u,W=ww,H2_I=ww.sum(axis=1),H1_I=np.array(0.),Hsym_lower=np.zeros(n))
    p0=load_inputs(params); ref=p0.ref
    X=(ww.transpose(0,2,1)@f).reshape(-1,n)
    shift=np.load(a.native_shift,allow_pickle=False)["effective_offset"]
    h=ref["oei"]-0.5*np.einsum("prrq->pq",ref["tei"])-.5*ref["electrons"]*p0.S+p0.beta_1*np.eye(pair.n)-pair.unpack(shift@X)
    ev,evec=eigh(h,check_finite=False)
    negative=evec[:,ev<0.]
    projector=negative@negative.T
    var=projector[pair.i,pair.j]*pair.d
    q=norm(var)
    pp=var/q
    source_hash=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    result=[]
    for rho in (0.,4.,16.,64.):
        w,trace=fit(t,f,ww,pp,rho,a.steps)
        check=evaluate_words(load_inputs(params|dict(W=w,H2_I=w.sum(axis=1))),d["actual"],edges,int(d["bits"]))["error_2"]
        assert abs(check-trace[-1][0])<5.e-9,(check,trace[-1])
        rec=dict(rho=rho,E2_Ha=check,trace=trace,normalized_Gram_error_along_projector_Ha=trace[-1][1],
                 gap_dual_change_on_same_projector_Ha=-2*q*q*(trace[-1][1]-trace[0][1]))
        np.savez_compressed(a.out/f"rho-{int(rho)}.npz",**(d|dict(w=w)))
        rec["archive_sha256"]=hashlib.sha256((a.out/f"rho-{int(rho)}.npz").read_bytes()).hexdigest()
        result.append(rec);print(rec,flush=True)
    a.out.joinpath("receipt.json").write_text(json.dumps(dict(archive_sha256=source_hash,
        negative_rank=negative.shape[1],steps=a.steps,arms=result),indent=2)+"\n")

if __name__=="__main__":
    main()
