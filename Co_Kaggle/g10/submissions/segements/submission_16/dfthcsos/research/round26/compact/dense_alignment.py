"""Globally align orbital slots for the same dense FeMoCo tensor and reprice."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from teacher_union import costs
from compact_qrom import bit_table
from address_regroup import N,digest

def fw_rank(table):
    # Slot prototype fit is a surrogate. Final acceptance must be real lookup pricing.
    return bit_table(table,6).astype(np.int8)

def ordering(actual,shape,window,iterations,mode):
    R,B,C=shape
    g=np.arange(R*B,dtype=int).reshape(R,B)
    src=fw_rank(actual[N:])
    ids=np.arange(R*B)+N
    banks=ids//window
    low=ids%window
    nbits=src.shape[1];width=window
    order=g.ravel().copy()
    history=[]
    # Fit one row-bit palette in the low offsets, with optional high offset
    # (data XOR coefficient per position in the physical high bank).
    for iteration in range(iterations):
        proc=src[order]
        low_count=np.bincount(low,minlength=width).clip(1)
        high_count=np.bincount(banks).clip(1)
        template=np.zeros((width,nbits),dtype=int)
        np.add.at(template,low,proc);template=(2*template>=low_count[:,None]).astype(np.int8)
        high=np.zeros((len(high_count),nbits),dtype=np.int8)
        if mode=="xor":
            for k in range(3):
                tmp=np.zeros_like(high,dtype=int);np.add.at(tmp,banks,proc^template[low])
                high=(2*tmp>=high_count[:,None]).astype(np.int8)
                tmp=np.zeros_like(template,dtype=int);np.add.at(tmp,low,proc^high[banks])
                template=(2*tmp>=low_count[:,None]).astype(np.int8)
        lab=(template[low]^high[banks]).astype(float)
        for group in range(R):
            ix=g[group]; w=src[ix].astype(float); l=lab[ix]
            D=w.sum(axis=1)[:,None]+l.sum(axis=1)[None,:]-2*(w@l.T)
            # Deterministic tie break favors preserving the current row slot.
            D+=1.e-7*(ix[:,None]!=order[ix][None,:])
            a,b=linear_sum_assignment(D)
            order[ix[b]]=ix[a]
        err=float(np.sum(src[order]!=lab));history.append(err)
    q=np.concatenate((np.arange(N),order+N))
    assert np.array_equal(np.sort(q),np.arange(len(actual)))
    return q,history

def main():
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("input",type=Path);c.add_argument("out",type=Path)
    c.add_argument("--steps",type=int,default=5)
    a=c.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    d=dict(np.load(a.input,allow_pickle=False));u=d["u"];w=d["w"];R,B,C=w.shape
    actual=d["actual"];bit=int(d["bits"]);assert bit==6
    # Strong invariant: all channel matrices X survive a simultaneous
    # permutation of orbital vectors and coefficient rows.
    ii,jj=np.tril_indices(N)
    feat=lambda z:z[...,ii]*z[...,jj]
    origin=w.transpose(0,2,1)@feat(u)
    records=[]
    ident=np.arange(len(actual))
    alternatives=[("original",ident,[])]
    for width in (16,32,64):
        for mode in ("majority","xor"):
            perm,tr=ordering(actual,w.shape,width,a.steps,mode)
            alternatives.append((f"{mode}-{width}",perm,tr))
    for label,perm,tr in alternatives:
        p=(perm[N:]-N).reshape(R,B)
        nw=np.take_along_axis(w,(p%B)[...,None],axis=1)
        nu=np.take_along_axis(u,(p%B)[...,None],axis=1)
        assert np.max(np.abs(nw.transpose(0,2,1)@feat(nu)-origin))<3.e-12
        arr=actual[perm]
        px=costs(arr,nw.shape,bit)[0]
        path=a.out/f"{label}.npz"
        np.savez_compressed(path,u=nu,w=nw,tree_edges=d["tree_edges"],bits=bit,actual=arr,words=arr[N:].reshape(R,B,-1))
        item=dict(label=label,target_fit_changed=False,
            raw_slot_template_error=tr,static_charge=px,
            changed_rows=int(np.sum(perm!=ident)),archive_sha256=digest(path))
        records.append(item);print(item,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(source_sha256=digest(a.input),
        scope="Stock exact lookup price for literal row-permuted molecular words; no full score",
        cases=records),indent=2)+"\n")

if __name__=="__main__":
    main()
