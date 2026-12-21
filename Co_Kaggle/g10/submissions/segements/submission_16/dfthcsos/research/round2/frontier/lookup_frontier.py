#!/usr/bin/env python3
"""Measure ANGLE counts for proxy FeMoCo tables under candidate target dimensions.

A proxy table retains all S14 one-body rows and samples a fixed distinct subset
of S14 two-body rows; then rounds to the study precision. No molecular fit is
asserted. These inputs are ONLY for cost benchmarking the existing compiler,
not a valid candidate without corresponding weights, tree, and accuracy checks.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import numpy as np


def gf2_rank(vectors):
    basis={}
    for v in vectors:
        while v:
            p=v.bit_length()-1
            if p not in basis:
                basis[p]=v
                break
            v^=basis[p]
    return len(basis)


def plan_counts(words,bits,J,lo,bank,active_output_basis,anf_coefficients):
    a,d = words.shape[0], J*bits
    n=(a-1).bit_length()
    if not 1<=lo<n or not 0<=bank<=n-lo:
        raise ValueError("Invalid address split")
    h=n-lo;rem=h-bank;L=1<<lo;M=1<<rem
    size_low=L-1-lo
    size_hi=max(M,bank-3) if bank else M-1-rem
    width=n+d+size_low+size_hi+2
    if width>128:
        return None
    cache=size_low+(M-1-rem)+((1<<bank)-1)*(M-1)
    cache+=sum(max(0,2*p.bit_count()-3) for p in range(1<<bank))
    literal=[]
    for delta in batches(words,J):
        table=((delta[...,None].astype(np.uint64)>>np.arange(bits,dtype=np.uint64)) & 1).reshape(a,d).astype(bool)
        active,_=active_output_basis(table)
        f=anf_coefficients(table).reshape(1<<h,L,d)
        steps=cache
        for p in range(1<<bank):
            z=f[(p<<rem)+(p==0):(p<<rem)+M,1:,:][:,:,list(active)]
            packed=np.packbits(z.transpose(2,0,1), axis=-1,bitorder="little")
            for part in packed:
                r=gf2_rank(int.from_bytes(x.tobytes(),"little") for x in part)
                steps+=(r+1)//2
        literal.append(steps)
    return dict(angle_T=2*sum(literal), circuit_width=width,forward_batch_T=literal,
                addr_bits=n,J=J,low_width=lo,bank_bits=bank)


def batches(words,J):
    pad=(-words.shape[1])%J
    words=np.pad(words,((0,0),(0,pad)))
    mats=words.reshape(words.shape[0],-1,J).transpose(1,0,2)
    result=mats.copy()
    result[1:]^=mats[:-1]
    return result


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--g10',type=Path,required=True)
    arg.add_argument('--out',type=Path,required=True)
    a=arg.parse_args()
    base=a.g10/"submissions/segements"
    src=np.load(base/"submission_14/dfthcsos/submission.npz",allow_pickle=False)
    sys.path.insert(0,str(base/"submission_16/dfthcsos"))
    sys.path.insert(0,str(a.g10/"competition_material/google-verifiable-quantum-circuit-compilation"))
    from banked_physical import active_output_basis,anf_coefficients,build_banked
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
    seed=20261220
    # Hold the same row order for paired precision comparisons. Draw a fixed
    # distinct subset of two-body words strided across individual S14 groups.
    order=np.random.default_rng(seed).permutation(src['angle_words'].shape[0]-76)
    result=[]
    for R,B,C in ((16,20,20),(27,15,12),(14,23,23)):
        pick=np.r_[np.arange(76),76+np.sort(order[:R*B])]
        raw=src['angle_words'][pick]
        for bits in (6,7,8):
            words=np.rint(raw/(1<<(12-bits))).astype(np.int64)%(1<<bits)
            H=SpinFreeData_V1(R,B,C,76,10,bits)
            o,i=H.outer_state_prep_qubit_cost(),H.inner_state_prep_qubit_cost()
            T=H.outer_state_prep()+H.inner_state_prep()+H.givens_rotations()
            n=(words.shape[0]-1).bit_length()
            lam=math.sqrt(559.1324731485038*3.914898)
            cand=[]
            for J in (3,5,7,8,10,12,15):
                for lo in range(3,min(7,n)):
                    for bank in range(n-lo+1):
                        z=plan_counts(words,bits,J,lo,bank,active_output_basis,anf_coefficients)
                        if not z:
                            continue
                        Q=o['persistent']+i['persistent']+J*bits+max(o['temporary'],i['temporary'],
                                                                      z['circuit_width']-J*bits-n)
                        z|=dict(T_heuristic=T,Q=Q,score_at_lambda_floor=lam*Q*(T+z['angle_T']))
                        cand.append(z)
            if not cand:
                continue
            best=min(cand,key=lambda z:z['score_at_lambda_floor'])
            delta=next(iter(batches(words,best['J'])))
            check=build_banked(delta,bits,best['low_width'],best['bank_bits'])
            assert check.operation_statistics().num_toffoli_like == best['forward_batch_T'][0], best
            assert check.num_qubits == best['circuit_width']
            rr=dict(R=R,B=B,C=C,bits=bits,rows=len(pick), configurations=len(cand),best=best)
            result.append(rr)
            print("proxy",R,B,C,bits,best['J'],best['angle_T'],best['score_at_lambda_floor'],flush=True)
            a.out.write_text(json.dumps(dict(scope=__doc__,selection_seed=seed,rows=result),indent=2,allow_nan=False)+"\n")

if __name__=='__main__':
    main()
