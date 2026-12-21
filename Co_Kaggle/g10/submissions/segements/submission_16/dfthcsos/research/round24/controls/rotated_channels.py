"""Lossless rotation of the molecular Gram square root before physical charts.

Rotation preserves the rank-truncated FeMoCo target. Only approximating its
rotated channels with grouped Givens words may introduce chemistry error.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from quantized_pursuit import read_target, quantize
from spectral_bank import grouped, choose_rows, fit_union, stock_pricing
from trim_witness import projection


def rotate(x, iterations, whitening):
    # Procrustes updates for the varimax objective on packed pair features.
    # Optimize in preweighted coordinates, but rotate the actual unweighted
    # square root by the same orthogonal factors.
    scales=np.maximum(np.linalg.norm(x,axis=1),.01)**whitening
    a=x/scales[:,None]
    o=np.eye(a.shape[1])
    history=[]
    for step in range(iterations+1):
        z=a@o
        energy=np.sum(z*z,axis=0)
        val=np.sum(z**4)-(energy@energy)/len(z)
        history.append(float(val))
        if step==iterations:
            break
        u,_,v=np.linalg.svd(a.T@(z**3-z*(energy/len(z))),full_matrices=False)
        o=u@v
    assert np.min(np.diff(history),initial=0.)>-1.e-7
    return x@o,history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--R",type=int,default=32);p.add_argument("--B",type=int,default=28)
    p.add_argument("--C",type=int,default=10);p.add_argument("--bits",type=int,default=8)
    p.add_argument("--rotate",type=int,default=12);p.add_argument("--sweeps",type=int,default=4)
    a=p.parse_args();a.out.mkdir(exist_ok=True)
    t,pair,edges=read_target(a.s14)
    d=dict(np.load(a.s14,allow_pickle=False))
    r,b,c,bt=a.R,a.B,a.C,a.bits
    n=len(t)
    ev,vec=eigh(t,subset_by_index=(n-r*c,n-1),check_finite=False)
    assert ev.min()>0.
    x=vec*np.sqrt(ev)
    ungrouped=x@x.T
    results=[]
    for name in ("spectral","rotated","weighted_rotated"):
        z,hist=(x,[]) if name=="spectral" else rotate(x,a.rotate,.5 if name=="weighted_rotated" else 0.)
        ge=norm(ungrouped-z@z.T)
        assert ge<1.e-9
        ch_norm=np.linalg.norm(z,axis=0)
        mats=pair.unpack((z/ch_norm).T)
        groups,_=grouped(mats,ch_norm,c,"affinity")
        # Baseline one-body words are placeholders. Only E2 is evaluated here.
        one=reconstruct_u_vectors(d["angle_words"][:pair.n]/2048,edges)
        one_words,_=quantize(one,edges,bt)
        words=[]; captures=[]
        for ids in groups:
            arr,cap=choose_rows(mats[ids],ch_norm[ids],(z/ch_norm)[:,ids],edges,pair,b,bt)
            words.append(arr);captures.append(cap)
        two=np.asarray(words)
        u=reconstruct_u_vectors(two.reshape(-1,pair.n-1)/(1<<(bt-1)),edges).reshape(r,b,pair.n)
        f=pair.feature(u)
        w=np.asarray([np.linalg.lstsq(row.T,z[:,ids],rcond=1.e-10)[0]
                   for row,ids in zip(f,groups)])
        wf,trace=fit_union(t,f,w,a.sweeps)
        allwords=np.concatenate((one_words,two.reshape(r*b,pair.n-1)))
        params=dict(U=u,W=wf,H2_I=wf.sum(axis=1),H1_I=np.array(0.),
                    Hsym_lower=np.zeros(n))
        check=evaluate_words(load_inputs(params),allwords,edges,bt)["error_2"]
        assert abs(check-trace[-1])<5.e-9
        price=stock_pricing(allwords,(r,b,c),bt)[0]
        lo=projection(t,f.reshape(r*b,n))
        rec=dict(name=name,shape=[r,b,c],bits=bt,E2_Ha=check,trace_Ha=trace,
            lower=lo,rotation_objective=hist,rotation_Gram_drift_Ha=ge,
            unrestricted_target_tail_Ha=norm(t-ungrouped),
            local_capture=captures,groups=groups,price=price)
        results.append(rec)
        print(name,trace,lo["lower_Ha"],price,flush=True)
        dst=a.out/f"{name}.npz"
        np.savez_compressed(dst,u=u,w=wf,actual=allwords,bits=np.array(bt),tree_edges=edges)
        rec["archive_sha256"]=hashlib.sha256(dst.read_bytes()).hexdigest()
    a.out.joinpath("receipt.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
