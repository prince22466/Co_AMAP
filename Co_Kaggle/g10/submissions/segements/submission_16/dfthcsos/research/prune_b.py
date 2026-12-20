"""FeMoCo76o113e B-axis physical basis screening. No verifier modifications."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from dfthcsos.verify import evaluate_words, heuristic_costs, load_inputs, passes_accuracy
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, reconstruct_u_vectors
from dfthcsos.scoreinfra.reference import FACTORIZATION_KEYS


def encode_vectors(vec, edges, bits):
    x = np.array(vec, dtype=np.float64, copy=True)
    words = np.empty((len(x), len(edges)), dtype=np.int64)
    for k in range(len(edges)-1, -1, -1):
        p,c = edges[k]
        wp, wc = x[:,p].copy(), x[:,c].copy()
        a = np.arctan2(wc, wp)
        words[:,k] = np.rint(a / np.pi * (1 << (bits-1))).astype(np.int64) % (1 << bits)
        x[:,p] = np.hypot(wp, wc)
        x[:,c] = 0.
    if not np.allclose(x[:,0],1., atol=1e-10) or not np.allclose(x[:,1:],0., atol=1e-10):
        raise ValueError("invalid tree inverse")
    return words


def pack_setup(inputs, word_table, tree, bits):
    n = inputs.num_orbitals
    r,b,c = inputs.w.shape
    vec = reconstruct_u_vectors(word_table / float(1 << (bits-1)), tree)
    u=vec[n:].reshape(r,b,n)
    ii,jj=np.tril_indices(n)
    scale=np.where(ii==jj,1.,np.sqrt(2.))
    p=(u[:,:,ii]*u[:,:,jj])*scale
    x=np.swapaxes(inputs.w,1,2) @ p
    identity=(ii==jj).astype(float)
    shift=inputs.S[ii,jj]*scale
    tei=inputs.ref["tei"][ii[:,None],jj[:,None],ii[None,:],jj[None,:]]*scale[:,None]*scale[None,:]
    refgram=tei+0.5*(np.outer(shift, identity)+np.outer(identity,shift))
    return n,p,x,vec,ii,jj,scale,refgram


def prune_modes(inputs, p, x, refgram, targets, mode):
    r,b,_ = p.shape
    width = x.shape[1]
    sel=np.tile(np.arange(b)[None,:],(r,1))
    w=inputs.w.copy()
    # Full Hessian for fitted X in each block. Rank check and a conservative ridge.
    prec=np.linalg.inv(p @ p.swapaxes(1,2)+1e-12*np.eye(b))
    E=(x.reshape(-1,x.shape[-1]).T @ x.reshape(-1,x.shape[-1])-refgram)
    snapshots={}
    target_set=set(targets)
    for k in range(b-1,min(targets)-1,-1):
        for i in range(r):
            pk=p[i,sel[i]]
            ww=w[i]
            gp=prec[i]
            if mode=="plain":
                d=int(np.argmin(np.sum(ww**2,axis=1)))
            elif mode=="projection":
                d=int(np.argmin(np.sum(ww**2,axis=1)/np.diag(gp)))
            elif mode=="chemical":
                # Exact change in the packed Hamiltonian residual under each
                # candidate's one-row rank update, not a surrogate norm.
                residual=(gp @ pk)/np.diag(gp)[:,None]
                a=(ww @ ww.T) @ pk
                bv=np.sum(ww**2,axis=1)
                ve=residual @ E
                v2=np.sum(residual**2,axis=1)
                aa=np.sum(a*a,axis=1)
                va=np.sum(residual*a,axis=1)
                dea=-4*np.sum(ve*a,axis=1)+2*bv*np.sum(ve*residual,axis=1)
                dsq=2*aa*v2+2*va*va+bv*bv*v2*v2-4*bv*va*v2
                d=int(np.argmin(dea+dsq))
                ad,vd=a[d],residual[d]
                E-=np.outer(ad,vd)
                E-=np.outer(vd,ad)
                E+=bv[d]*np.outer(vd,vd)
            else:
                raise ValueError(mode)
            keep=np.arange(k+1)!=d
            coef=-gp[keep,d]/gp[d,d] if mode!="plain" else np.zeros(k)
            wi=ww[keep]+coef[:,None]*ww[d]
            pi=gp[np.ix_(keep,keep)]-np.outer(gp[keep,d],gp[d,keep])/gp[d,d]
            if i==0:
                nws=np.empty((r,k,width),dtype=float)
                nps=np.empty((r,k,k),dtype=float)
                nsl=np.empty((r,k),dtype=np.int64)
            nws[i]=wi
            nps[i]=pi
            nsl[i]=sel[i,keep]
        w,prec,sel=nws,nps,nsl
        if k in target_set:
            snapshots[k]=(sel.copy(),w.copy())
        if mode=="chemical":
            print(f"chemical B={k} incremental residual {np.linalg.norm(E):.8f}",flush=True)
    return snapshots


def evaluate_snapshot(inputs, p, ii,jj,scale, tree, bits, words, n, sel, w, out=None):
    r,nb,c=w.shape
    ri=np.arange(r)[:,None]
    ww=inputs.W
    X=w.swapaxes(1,2) @ p[ri,sel]
    new_h1=inputs.ref["h1_thc"] - 0.5*inputs.ref["electrons"]*inputs.S + inputs.beta_1*np.eye(n)
    body=np.einsum("rc,rcj->j",ww,X,optimize=True)/scale
    shifted=np.empty((n,n),dtype=float)
    shifted[ii,jj]=body
    shifted[jj,ii]=body
    new_h1=new_h1-shifted
    _, vec=np.linalg.eigh(new_h1)
    w1=encode_vectors(vec.T,tree,bits)
    q=np.concatenate([w1,words[n:].reshape(r,-1,n-1)[ri,sel].reshape(r*nb,n-1)])
    par={k:inputs.params[k] for k in FACTORIZATION_KEYS}
    # W is already decoded/native in this lab; hold the separate native
    # identity coefficients fixed and translate back to NPZ convention.
    par["W"]=w
    par["H2_I"]=ww+w.sum(axis=1)
    par["U"]=inputs.params["U"][ri,sel]
    from dataclasses import replace
    candidate=replace(inputs,params=par,w=w,W=ww,factorization_file=None)
    m=evaluate_words(candidate,q,tree,bits)
    h=heuristic_costs(n,r,nb,c,bits)
    # Perfect J=1 loader structural bound for this exact coefficient prior.
    floor=float(m["lambda_eff"]*h["toffoli"]*(h["qubits"]+bits))
    report={"B":nb,"passed_chemistry":passes_accuracy(m),"metrics":m,"cost_floor_zero_lookup_J1":floor,
            "T_internal":h["toffoli"],"Q_internal":h["qubits"],
            "removed_per_group":[sorted(set(range(p.shape[1]))-set(k.tolist())) for k in sel]}
    if out is not None and report["passed_chemistry"]:
        np.savez_compressed(out,angle_words=q,tree_edges=tree,**par)
    return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("s14",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--modes",nargs="+",default=("plain","projection"))
    cli.add_argument("--targets",nargs="+",type=int,default=(59,58,56,52,48))
    cli.add_argument("--bits",type=int,default=12)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.s14,allow_pickle=False) as f:
        words=np.array(f["angle_words"])
        tree=np.array(f["tree_edges"])
    inp=load_inputs(args.s14)
    n,p,x,vec,ii,jj,scale,refgram=pack_setup(inp,words,tree,args.bits)
    raw=x.reshape(-1,x.shape[-1])
    print(f"construction {p.shape=} {x.shape=} baseline packed residual {np.linalg.norm(raw.T@raw-refgram)}",flush=True)
    result=[]
    for mode in args.modes:
        snapshots=prune_modes(inp,p,x,refgram,args.targets,mode)
        for width,(sel,w) in snapshots.items():
            tic=perf_counter()
            r=evaluate_snapshot(inp,p,ii,jj,scale,tree,args.bits,words,n,sel,w,args.out/f"{mode}_B{width}.npz")
            r.update(mode=mode,compute_seconds=perf_counter()-tic)
            result.append(r)
            text=json.dumps(r,sort_keys=True)
            print(text[:text.index('"removed_per_group"')],flush=True)
            (args.out/"bprune.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":
    main()
