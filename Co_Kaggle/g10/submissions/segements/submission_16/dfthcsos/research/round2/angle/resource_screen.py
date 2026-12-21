"""Static exact-angle resource budget and compact FeMoCo fixture screen.

This tool does not evaluate chemical accuracy or declare a Kaggle result.
The predictions are compiler resource counts. Quoted score uses explicitly
provided or hypothetical lambda_eff with unchanged shape/precision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import numpy as np

from compact_qrom import bit_table
from banked_anf import anf_coefficients, output_basis
from banked_screen import packed_rank
from measured_copy import make_plan
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas, load_angle_words
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1


S14 = 3_355_599_588.3155375
TARGET = S14 / 30


def entropy(probability):
    p = np.asarray(probability,dtype=float)
    good = (p>0)&(p<1)
    p = p[good]
    return float(np.sum(-p*np.log2(p)-(1-p)*np.log2(1-p)))


def banked_counts(f, n, d, ell, b):
    """Match the prior independent banked compiler's exact static gate count."""
    L = 1 << ell
    h = n-ell
    M = 1 << (h-b)
    dl = L-1-ell
    sz = max(M,b-3) if b else M-1-h
    if n+d+dl+sz+2>128:
        return None
    cost = dl
    f = f.reshape(1<<h,L,d)
    active = np.flatnonzero(f.any(axis=(0,1)))
    for k in range(1<<b):
        cost += (M-1+max(0,2*k.bit_count()-3)) if k else (M-1-(h-b))
        v = f[k*M+int(k==0):(k+1)*M,1:,:]
        cost += sum((packed_rank(v[:,:,j].T)+1)//2 for j in active)
    return cost, dl+sz+2


def gray_counts(f, n, d, k):
    low = n-k
    scratch = max(k-1, low if k>1 else low-1,0)
    if n+d+scratch>128:
        return None
    # Positive-plan cost identical to compact_qrom with input padding.
    def visit(a):
        if len(a)==1 or np.all(a==a[0]):
            return 0
        if len(a)==2:
            return 1
        half=len(a)//2
        return 1 + visit(a[:half]) + visit(a[half:])
    cost = 0 if k==1 else (1<<k)*(k-2)+k-1
    cost += sum(visit(block) for block in f.reshape(1<<k,1<<low,d))
    return cost,scratch


def details(words, R,B,C,beta,lam,J, *, affine_bank=True):
    n=(len(words)-1).bit_length()
    if n+J*beta>128:
        return None
    base=SpinFreeData_V1(R,B,C,76,10,beta)
    o,i=base.outer_state_prep_qubit_cost(),base.inner_state_prep_qubit_cost()
    state_t=base.outer_state_prep()+base.inner_state_prep()+base.givens_rotations()
    persist=o["persistent"]+i["persistent"]+J*beta
    shared=max(o["temporary"],i["temporary"])
    opts=[]
    delta=batch_deltas(words,J)
    stats=[]
    for d in delta:
        table=bit_table(d,beta)
        rank=packed_rank(table.T)
        table_a=np.zeros((1<<n,table.shape[-1]),dtype=bool)
        table_a[:len(words)]=table
        table_b,_ = output_basis(table) if affine_bank else (table,[])
        f=anf_coefficients(table_b)
        cand=[]
        for ell in range(1,n):
            q=make_plan(d,beta,ell)
            if q.qubits<=128:
                cand.append(("measured-copy",ell,None,q.toffoli,q.workspace))
            for b in range(0,n-ell+1):
                check=banked_counts(f,n,J*beta,ell,b)
                if check:
                    cand.append(("banked-anf",ell,b,*check))
        for k in range(1,n+1):
            check=gray_counts(table_a,n,J*beta,k)
            if check:
                cand.append(("gray-prefix",k,None,*check))
        if not cand:
            return None
        opts.append(cand)
        stats.append({
            "rank":rank, "columns":table.shape[-1],
            "entropy_per_bit":entropy(table.mean(axis=0))/table.shape[-1],
            "unique_deltas":len(np.unique(d,axis=0)),
            "zero_delta_fraction":float(np.mean(d==0)),
        })
    # Joint optimization by tallest allowed scratch cap.
    rows=[]
    for cap in sorted(set(x[4] for o in opts for x in o)):
        if any(not any(x[4]<=cap for x in o) for o in opts):
            continue
        selected=[min((x for x in o if x[4]<=cap),key=lambda x:(x[3],x[4])) for o in opts]
        q=persist+max(shared,max(x[4] for x in selected))
        t=state_t+2*sum(x[3] for x in selected)
        rows.append((lam*t*q,t,q,selected))
    val,t,q,selected=min(rows,key=lambda x:x[0])
    fixed_q = persist + shared
    return dict(beta=beta,J=J, T=t,Q=q,score=val,
        heuristic_T=state_t, min_Q_with_zero_angles=fixed_q,
        heuristic_score_floor=lam*state_t*fixed_q,
        angle_T_allowed_one_pass=math.floor((TARGET/(lam*q)-state_t)/2),
        angle_T= (t-state_t)//2,
        MAX_ANGLE_Q=n+J*beta+max(x[4] for x in selected),
        banks=[dict(method=x[0],split=x[1],bank_bits=x[2],T=x[3],tmp=x[4]) for x in selected],
        table_stats=stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz",type=Path)
    p.add_argument("--brot",type=int,required=True)
    p.add_argument("--lambda-eff",type=float,required=True)
    p.add_argument("--J",nargs="+",type=int,default=[3,4,5,6,7,8,9,10])
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    words=load_angle_words(args.npz)
    with np.load(args.npz,allow_pickle=False) as z:
        R,B,C=z["W"].shape
    result=[]
    for J in args.J:
        r=details(words,R,B,C,args.brot,args.lambda_eff,J)
        if r:
            result.append(r)
            print(json.dumps({k:v for k,v in r.items() if k not in ("banks","table_stats")}),flush=True)
    result.sort(key=lambda r:r["score"])
    args.out.write_text(json.dumps(dict(RBC=[R,B,C], rows=len(words),lambda_eff=args.lambda_eff,
         target_score=TARGET, scope="static conditional resource and not verified chemistry", plans=result),indent=2))


if __name__=="__main__":
    main()
