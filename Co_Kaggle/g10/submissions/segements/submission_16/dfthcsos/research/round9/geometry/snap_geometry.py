"""Diagnostic only: project ANGLE column snaps onto the molecular Gram residual.

All factorization weights are frozen and no submission is emitted. Use two
distinct compact FeMoCo input dictionaries to test cross-pilot generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from frozen_dictionary import target

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def from_archive(path):
    with np.load(path,allow_pickle=False) as d:
        return d["words"],d["w"],d["tree_edges"],int(d["bits"])

def packed_channels(words,w,edges,bits,support):
    i,j,s=support
    R,B,C=w.shape
    u=reconstruct_u_vectors(words.reshape(-1,len(edges)) / (1<<(bits-1)),edges)
    A=(u[:,i]*u[:,j]*s).reshape(R,B,-1)
    return (w.transpose(0,2,1)@A).reshape(R*C,-1)

def rounded(words,pick,bits,stride):
    d=words.copy()
    d[...,pick]=(stride*np.rint(words[...,pick]/stride).astype(np.int64))%(1<<bits)
    return d

def signatures(words,w,edges,bits,support,T,stride,probe_count,seed=31094):
    X=packed_channels(words,w,edges,bits,support)
    R=T-X.T@X
    # E2 squared's differential in channel space, <gradient,dX>.
    gradient=-4*(X@R)
    # Approximate inner products of Gram perturbations using probe vectors.
    p=np.random.default_rng(seed).choice((-1.,1.),size=(X.shape[1],probe_count))
    p /= np.sqrt(probe_count)
    xp=X@p
    c=np.empty(len(edges)); h=np.empty_like(c)
    sketches=np.empty((len(edges),T.shape[0]*probe_count))
    flat=words.reshape(-1,len(edges))
    v=np.zeros((len(flat),len(edges)+1))
    v[:,0]=1.
    weight=np.square(w).sum(axis=-1).ravel()
    for k,(a,b) in enumerate(edges):
        candidate=rounded(words,[k],bits,stride)
        dX=packed_channels(candidate,w,edges,bits,support)-X
        c[k]=np.vdot(gradient,dX)
        sketches[k]=(dX.T@xp+X.T@(dX@p)).ravel()
        va,vb=v[:,a].copy(),v[:,b].copy()
        step=np.pi/(1<<(bits-1))
        shift=(np.rint(flat[:,k]/stride)*stride-flat[:,k])*step
        h[k]=np.dot(weight,(va*va+vb*vb)*shift*shift)
        co,si=np.cos(flat[:,k]*step),np.sin(flat[:,k]*step)
        v[:,a]=va*co-vb*si;v[:,b]=va*si+vb*co
    return c,h,sketches@sketches.T

def coupled(c,M,count):
    # Marginal of sum c_j + ||sum_j sketch_j||^2. The sketch is
    # only a proposal ranking; unknown nonlinear interactions remain.
    remaining=np.ones(len(c),dtype=bool)
    choices=[]
    work=c+np.diag(M)
    for _ in range(count):
        j=int(np.argmin(np.where(remaining,work,np.inf)))
        choices.append(j);remaining[j]=False
        work=work+2*M[j]
    return np.sort(choices)

def masks(c,h,M,count):
    return {"r8_row_sensitivity":np.argsort(h,kind="stable")[:count],
            "gram_curvature_only":coupled(c*0.,M,count),
            "signed_gram_curvature":coupled(c,M,count),
            "signed_independent":np.argsort(c+np.diag(M),kind="stable")[:count],
            "deterministic_random":np.random.default_rng(1285).choice(len(c),count,replace=False)}

def score(words,pick,w,edges,bits,support,T,stride):
    projected=rounded(words,pick,bits,stride)
    assert np.all(projected[...,pick]%stride==0)
    X=packed_channels(projected,w,edges,bits,support)
    return float(np.linalg.norm(T-X.T@X))

def selftest():
    np.testing.assert_array_equal(coupled(np.array([1.,2.,3.]),np.zeros((3,3)),2),[0,1])
    M=np.array([[9.,-9.,0.],[-9.,9.,0.],[0.,0.,1.]])
    np.testing.assert_array_equal(coupled(np.array([-10.,0.,0.]),M,2),[0,1])
    rng=np.random.default_rng(783);n=4
    i,j=np.tril_indices(n);support=(i,j,np.sqrt(2-(i==j).astype(float)))
    edges=np.array([[0,1],[0,2],[1,3]])
    words=rng.integers(0,32,(2,3,n-1));w=rng.normal(size=(2,3,2))
    x=packed_channels(words,w,edges,5,support)
    z=rng.normal(size=(4,len(i)));T=z.T@z
    c,h,H=signatures(words,w,edges,5,support,T,4,512)
    dX=packed_channels(rounded(words,[1],5,4),w,edges,5,support)-x
    t=1e-4
    fun=lambda X: np.linalg.norm(T-X.T@X)**2
    exact=(fun(x+t*dX)-fun(x-t*dX))/(2*t)
    np.testing.assert_allclose(c[1],exact,rtol=3e-8,atol=3e-8)
    np.testing.assert_allclose(H,H.T,atol=1.e-12,rtol=0.)
    assert np.all(h>=0.) and np.min(np.linalg.eigvalsh(H))> -1.e-10
    print("synthetic signed differential and sketch PSD checks passed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--g10",type=Path);p.add_argument("--fcidump",type=Path)
    p.add_argument("--cases",type=Path,nargs=2)
    p.add_argument("--out",type=Path)
    p.add_argument("--probes",type=int,default=32)
    p.add_argument("--stride",type=int,default=4)
    p.add_argument("--columns",type=int,default=18)
    a=p.parse_args()
    if a.self_test:selftest()
    if not a.cases:return
    n,i,j,s,T=target(a.g10,a.fcidump)
    assert n==76
    support=i,j,s
    data=[from_archive(q) for q in a.cases]
    np.testing.assert_array_equal(data[0][2],data[1][2])
    assert data[0][3]==data[1][3]
    results=[]
    for A,(words,w,edges,bits) in enumerate(data):
        c,h,H=signatures(words,w,edges,bits,support,T,a.stride,a.probes)
        choices=masks(c,h,H,a.columns)
        row=[]
        for B,(uw,v,ee,nb) in enumerate(data):
            baseline=score(uw,[],v,ee,nb,support,T,a.stride)
            tests={}
            for name,pick in choices.items():
                after=score(uw,pick,v,ee,nb,support,T,a.stride)
                tests[name]=dict(columns=sorted(pick.tolist()),e2_ha=after,
                                 change_ha=after-baseline)
            row.append(dict(calibration=A,test=B,same_pilot=A==B,
                            base_e2_ha=baseline, tests=tests))
            print(json.dumps(row[-1]),flush=True)
        results.extend(row)
    report=dict(scope=__doc__, shape=list(data[0][1].shape),bits=data[0][3],
                probe_count=a.probes,stride=a.stride,columns=a.columns,
                cases=[dict(label=k,sha256=sha(q)) for k,q in enumerate(a.cases)],
                results=results)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
