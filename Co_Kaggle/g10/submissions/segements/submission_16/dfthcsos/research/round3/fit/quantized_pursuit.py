"""Original fixed-FeMoCo greedy block pursuit in the quantized molecular chart.

Every proposed B-vector dictionary is decoded at its intended precision. The
block coefficient optimum for fixed words is computed by PSD projection of
the remaining packed-pair target. No competition code is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh


class PairBasis:
    def __init__(self, n):
        self.n = n
        self.i, self.j = np.tril_indices(n)
        self.d = np.where(self.i == self.j, 1., np.sqrt(2.))

    def feature(self, u):
        return u[..., self.i] * u[..., self.j] * self.d

    def unpack(self, x):
        a = np.zeros((*x.shape[:-1], self.n, self.n))
        a[..., self.i, self.j] = x / self.d
        a[..., self.j, self.i] = x / self.d
        return a


def quantize(v, edges, bits):
    x = v.copy()
    words = np.empty((len(x),len(edges)), np.int64)
    shift = 1 << (bits - 1)
    for k in range(len(edges)-1,-1,-1):
        p,c=edges[k]
        a,b=x[:,p].copy(),x[:,c].copy()
        words[:,k]=np.rint(np.arctan2(b,a)/np.pi*shift).astype(np.int64)%(2*shift)
        x[:,p]=np.hypot(a,b)
        x[:,c]=0.
    if not np.allclose(x[:,0],1.,rtol=0,atol=2e-10):
        raise ArithmeticError("Angle encoder could not collapse unit vectors")
    out = np.zeros_like(v)
    out[:, 0] = 1.
    for k, (p, c) in enumerate(edges):
        a, b = out[:,p].copy(), out[:,c].copy()
        t = words[:,k] * (np.pi / shift)
        out[:, p] = a*np.cos(t)-b*np.sin(t)
        out[:, c] = a*np.sin(t)+b*np.cos(t)
    return words, out


def fit_block(residual, chart, cap):
    # F = L diag(s) V. The locally optimal physical Gram supported on
    # row(F) is the positive part of V M V.T, capped at C channels.
    l,s,v=np.linalg.svd(chart, full_matrices=False)
    keep=s>max(s[0]*2e-10,1e-14)
    l,s,v=l[:,keep],s[keep],v[keep]
    e,q=eigh(v@residual@v.T,check_finite=False)
    where=np.flatnonzero(e>0)[-cap:]
    z=q[:,where] * np.sqrt(e[where])
    w=(l/s) @ z
    x=z.T @ v
    out=np.zeros((len(chart),cap))
    out[:,:len(where)]=w
    return float(np.sum(e[where]**2)),out,x


def make_starts(residual, pair, width, rng, mode_count, diagcross=False):
    n=pair.n
    k=min(len(residual)-1,mode_count)
    if len(residual)<=k+1:
        ev,v=eigh(residual,check_finite=False)
        ev,v=ev[-k:][::-1],v[:,-k:][:,::-1]
    else:
        ev,v=eigsh(residual,k=k,which="LA",v0=rng.standard_normal(len(residual)),
                   tol=1e-7,maxiter=300)
        ev,v=ev[::-1],v[:,::-1]
    s=pair.unpack(v.T)
    for j in range(min(3,k)):
        e,w=eigh(s[j],check_finite=False)
        yield "anchor_"+str(j),w[:,np.argsort(np.abs(e))[::-1][:width]].T
    pos=np.maximum(ev,0.)
    density=np.einsum("i,ipq,iqs->ps",pos,s,s,optimize=True)
    _,w=eigh(density,check_finite=False)
    yield "weighted_density", w[:,-width:].T
    d=np.diag(residual)[pair.i==pair.j]
    yield "explicit_diagonal",np.eye(n)[np.argsort(-d)[:width]]
    # Mixed atom bank: candidate orbital eigenvectors from multiple leading
    # residual modes, explicitly selected by cheap approximate interactions
    # in the top residual eigenspace. Whole-block choice is then exact above.
    atoms=[]
    for matrix in s:
        e,w=eigh(matrix,check_finite=False)
        atoms.extend(w[:,np.argsort(np.abs(e))[::-1][:min(width,10)]].T)
    atoms=np.concatenate((np.array(atoms),np.eye(n)))
    f=pair.feature(atoms)
    y=(f@v)*np.sqrt(pos)
    weighted=(y@y.T)
    physical=f@f.T
    pivot=[]
    for _ in range(width):
        if not pivot:
            g=np.diag(weighted)
        else:
            cross=physical[:,pivot]
            c=np.linalg.lstsq(physical[np.ix_(pivot,pivot)],cross.T,rcond=1e-10)[0].T
            g=np.square(y-c@y[pivot]).sum(axis=1)
            g/=np.maximum(1e-10,np.diag(physical)-np.sum(c*cross,axis=1))
        if pivot:
            g[pivot]=-np.inf
        pick=int(np.argmax(g))
        pivot.append(pick)
    yield "mixed_residual_atoms",atoms[pivot]

    if diagcross:
        # Keep each diagonal signal coupled to its actual off-diagonal
        # response. With residual blocks [A,B;B.T,C], these are columns
        # of [A;B.T] A^(-1/2) in the positive eigenspace of A.
        diag_idx=np.flatnonzero(pair.i==pair.j)
        cross=residual[:,diag_idx]
        val,base=eigh(cross[diag_idx,:],check_finite=False)
        use=np.flatnonzero(val>1e-9)[-min(6,mode_count):][::-1]
        if len(use):
            modes=(cross@base[:,use]) / np.sqrt(val[use])
            channels=pair.unpack(modes.T)
            for j in range(min(3,len(channels))):
                evc,vec=eigh(channels[j],check_finite=False)
                yield "linked_cross_"+str(j),vec[:,np.argsort(np.abs(evc))[::-1][:width]].T
            density=np.einsum("ipq,iqs->ps",channels,channels,optimize=True)
            _,vec=eigh(density,check_finite=False)
            yield "linked_cross_density",vec[:,-width:].T


def greedy(t, pair, edges, rank, width, copies, bits, sweeps, modes, seed, diagcross=False):
    rng=np.random.default_rng(seed)
    residual=t.copy()
    groups=[]
    trace=[{"choice":"start","e2_ha":float(np.linalg.norm(t))}]
    for sweep in range(sweeps+1):
        for r in range(rank):
            old = groups[r] if r<len(groups) else None
            if old is not None:
                residual+=old[4].T@old[4]
            candidates=list(make_starts(residual,pair,width,rng,modes,diagcross))
            if old is not None:
                candidates.append(("prior_dictionary",old[2]))
            selected=None
            tested={}
            for name,new in candidates:
                word,u=quantize(new,edges,bits)
                gain,w,x=fit_block(residual,pair.feature(u),copies)
                tested[name]=gain
                if selected is None or gain>selected[0]:
                    selected=(gain,word,u,w,x,name)
            if old is not None:
                # A quantization/sign chart can move an equivalent stored
                # row by a lattice step; include exact stored words.
                gain,w,x=fit_block(residual,pair.feature(old[2]),copies)
                if gain>selected[0]:
                    selected=(gain,old[1],old[2],w,x,"unchanged_words")
            if r<len(groups): groups[r]=selected
            else: groups.append(selected)
            residual-=selected[4].T@selected[4]
            row={"sweep":sweep,"group":r,"e2_ha":float(np.linalg.norm(residual)),
                 "choice":selected[-1],"gain2":selected[0],"tested_gain2":tested}
            trace.append(row)
            print(json.dumps(row),flush=True)
    return groups,trace


def read_target(source):
    from dfthcsos.verify import load_inputs
    p=load_inputs(source)
    n=p.num_orbitals
    pair=PairBasis(n)
    i,j,d=pair.i,pair.j,pair.d
    diag=(i==j).astype(float)
    ref=p.ref
    m=ref["tei"][i[:,None],j[:,None],i[None,:],j[None,:]].astype(float)
    s=p.S[i,j]
    m+=.5*(s[:,None]*diag[None,:]+diag[:,None]*s[None,:])
    m*=d[:,None]*d[None,:]
    with np.load(source, allow_pickle=False) as archive:
        edges=archive["tree_edges"]
    return m,pair,edges


def check():
    pair=PairBasis(4)
    t=np.zeros((10,10))
    f=pair.feature(np.eye(4))
    t=f.T@np.diag([8.,3.,1.,.5])@f
    gain,w,x=fit_block(t,f,4)
    np.testing.assert_allclose(w.T@f,x)
    np.testing.assert_allclose(gain,np.square(t).sum())
    edges=np.column_stack((np.zeros(3,np.int64),np.arange(1,4)))
    word,u=quantize(np.eye(4),edges,8)
    np.testing.assert_allclose(u,np.eye(4),atol=1e-14)
    groups, trace=greedy(t,pair,edges,2,2,2,8,1,3,571,diagcross=True)
    x=np.concatenate([g[4] for g in groups])
    np.testing.assert_allclose(trace[-1]["e2_ha"],np.linalg.norm(t-x.T@x),atol=1e-12)
    if trace[-1]["e2_ha"]>trace[2]["e2_ha"]+1e-12:
        raise ArithmeticError("A sweep increased residual")
    print("synthetic block optimum, quantized unit vectors, and residual accounting passed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--R",type=int,default=16)
    parser.add_argument("--B",type=int,default=20)
    parser.add_argument("--C",type=int,default=20)
    parser.add_argument("--bits",type=int,default=8)
    parser.add_argument("--sweeps",type=int,default=1)
    parser.add_argument("--modes",type=int,default=6)
    parser.add_argument("--seed",type=int,default=839)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--diagcross",action="store_true")
    a=parser.parse_args()
    if a.test:
        check()
        return
    if a.source is None or a.out is None:
        parser.error("--source and --out are required outside --test")
    if min(a.R,a.B,a.C,a.bits,a.modes)<1 or a.C>a.B:
        parser.error("Invalid rank, bases, copies, precision or mode count")
    a.out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    t,pair,edges=read_target(a.source)
    groups,trace=greedy(t,pair,edges,a.R,a.B,a.C,a.bits,a.sweeps,a.modes,a.seed,a.diagcross)
    w=np.stack([g[3] for g in groups]);u=np.stack([g[2] for g in groups])
    x=np.concatenate([g[4] for g in groups])
    e2=float(np.linalg.norm(t-x.T@x))
    np.testing.assert_allclose(e2,trace[-1]["e2_ha"],rtol=1e-10,atol=1e-12)
    np.savez_compressed(a.out/"diagnostic_seed.npz",u=u,w=w,bits=a.bits,
                          words=np.stack([g[1] for g in groups]),tree_edges=edges)
    source_hash=hashlib.sha256(a.source.read_bytes()).hexdigest()
    d={"scope":"Two-body diagnostic only. Direct fixed shifted Gram error, not a submission or verifier pass.",
       "shape":[a.R,a.B,a.C],"bits":a.bits,"e2_ha":e2,"e2_limit_ha":.020,
       "trajectory":trace,"seconds":time.monotonic()-start,"seed":a.seed,"diagcross":a.diagcross,
       "source_npz_sha256":source_hash,"methods":"Quantized greedy residual spectral block pursuit with mixed atom dictionary candidates. PSD Gram coefficients are exact rank-capped projection in each proposed span."}
    (a.out/"receipt.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in d.items() if k!="trajectory"}),flush=True)


if __name__=="__main__":
    main()

