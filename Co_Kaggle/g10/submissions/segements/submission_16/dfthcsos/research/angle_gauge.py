"""Lossless physical projector gauge for the FeMoCo angle words.

The domain is the existing rooted ordered Givens tree. The emitted table uses
the original public bit width. One angular sign bit is duplicated, allowing
an internal molecular lookup to compute it once and copy the delta with CX.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def short_words(v, edges, bits):
    """Inverse tree with a physically arbitrary sign on eliminated nodes."""
    v = np.asarray(v, dtype=float).copy()
    v *= np.where(v[:,0] < 0, -1.0, 1.0)[:,None]
    words = np.empty((len(v),len(edges)), dtype=np.int64)
    units=(2**(bits-1))/np.pi
    for i,(p,c) in reversed(list(enumerate(edges))):
        x,y=v[:,p].copy(),v[:,c].copy()
        radius=np.hypot(x,y)
        sign=np.where((x < 0) & (p != 0), -1.0, 1.0)
        theta=np.where(radius > 0,np.arctan2(sign*y,sign*x),0.0)
        words[:,i]=np.rint(units*theta).astype(np.int64)
        v[:,p],v[:,c]=sign*radius,0.0
    return words%(2**bits)


def remove_positive_right_angles(short, edges, bits):
    mod=1<<bits
    quarter=mod//4
    a=np.asarray(short, dtype=np.int64).copy()
    if np.any((a > quarter) & (a < 3*quarter)):
        raise ValueError("Expected principal angles in [-pi/2, pi/2]")
    n = len(edges)+1
    created = np.full(n,-1,dtype=int)
    outgoing = [[] for _ in range(n)]
    for k,(p,c) in enumerate(edges):
        if c==0 or created[c]>=0 or (p!=0 and created[p]<0):
            raise ValueError("Invalid rooted top-down tree")
        created[c]=k
        outgoing[p].append(k)
    # Once a node has moved its entire amplitude to a child on a right
    # angle, all later rotations starting from that node can be zero.
    live=np.zeros((len(a),n),dtype=bool)
    live[:,0]=True
    for k,(p,c) in enumerate(edges):
        a[:,k] *= live[:,p]
        live[:,c]=live[:,p] & (a[:,k]!=0)
        live[:,p] &= (a[:,k]!=quarter) & (a[:,k]!=3*quarter)
    for k in range(len(edges)-1,-1,-1):
        ids=np.flatnonzero(a[:,k]==quarter)
        if not len(ids):
            continue
        p=int(edges[k,0])
        entry=created[p]
        if entry>=0:
            # Flip sign entering node p. Ancestor's co-branch is unchanged.
            a[ids,entry]=(-a[ids,entry])%mod
        # Negating preceding angles from p keeps all their child amplitudes
        # unchanged under the entering sign flip. If p is the root, there
        # is no entering sign flip and these branches flip together, which
        # yields a physically identical globally negated vector.
        for j in outgoing[p]:
            if j>=k:
                break
            a[ids,j]=(-a[ids,j])%mod
        a[ids,k]=3*quarter
    if np.any(((a>>(bits-1))^(a>>(bits-2)))&1):
        raise AssertionError("Molecular gauge did not duplicate the top bit")
    return a


def gauge_words(words, edges, bits):
    """Return gauge-transformed words, preserving every physical projector."""
    if not 3<=bits<=30:
        raise ValueError("Supported finite precision bits: 3 to 30")
    scale=2**(bits-1)
    target=reconstruct_u_vectors(words/scale,edges)
    new=remove_positive_right_angles(short_words(target,edges,bits),edges,bits)
    actual=reconstruct_u_vectors(new/scale,edges)
    direction=np.where(np.sum(actual*target,axis=1)<0.0,-1.0,1.0)
    err=float(np.max(np.abs(actual-target*direction[:,None])))
    if err>1e-11:
        raise ValueError(f"Different physical vector after gauge: max aligned error {err}")
    return new, err


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bits",type=int,required=True)
    arg=parser.parse_args()
    with np.load(arg.input,allow_pickle=False) as dat:
        raw = {k:dat[k] for k in dat.files}
    w=raw["angle_words"]; new,err=gauge_words(w,raw["tree_edges"],arg.bits)
    raw["angle_words"]=new
    with arg.output.open("xb") as f:
        np.savez_compressed(f,**raw)
    print(json.dumps({"physical_max_aligned_error":err,
            "words_changed":int(np.sum(new!=w)), "words_total":w.size,
            "original_sign_bit_differences":int(np.sum(((w>>(arg.bits-1))^(w>>(arg.bits-2)))&1)),
            "gauge_sign_bit_differences":int(np.sum(((new>>(arg.bits-1))^(new>>(arg.bits-2)))&1))}))


if __name__=="__main__":
    main()
