"""Reprice fixed FeMoCo R19 row/channel selection with the stock compiler.

Exact stock operation counts cross-checked against emitted circuits. Trimming
receipts are diagnostics, not acceptance. Finite layout grid is not a bound on
all possible circuits.
"""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm

from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import heuristic_costs
from quantized_pursuit import read_target
from compact_lookup_frontier import dfs_dims, mixed_count
from compact_qrom import bit_table
from prefix_dfs import anf_coefficients, build_cached_prefix, output_basis
from trim_witness import CAP

GATE=.020
LAM=49.40245516
BITS=10
JS=(3,4,5,6)
LS=(4,5,6)


def grid(words,r,b,c):
    addr=(len(words)-1).bit_length()
    prep=heuristic_costs(76,r,b,c,BITS)
    cards=[]
    assert len(words)==76+r*b
    for j in JS:
        valid=[]
        for low,k in product(LS,range(addr)):
            if low+k>addr:
                continue
            width,fixed=dfs_dims(addr,j*BITS,low,k)
            if width>128:
                continue
            q=prep["persistent_qubits"]+j*BITS+max(
                prep["temporary_qubits"],width-addr-j*BITS)
            cap=math.floor((CAP/(LAM*q)-prep["toffoli"])/2)
            valid.append((low,k,width,fixed,q,cap))
        if not valid:
            continue
        deltas=list(batch_deltas(words,j))
        transforms=[anf_coefficients(output_basis(bit_table(d,BITS))[0]) for d in deltas]
        for low,k,width,fixed,q,cap in valid:
            counts=[fixed+mixed_count(f,low,k) for f in transforms]
            total=sum(counts)
            cost=(prep["toffoli"]+2*total)*q*LAM
            cards.append(dict(J=j,low=low,k=k,Q=q,ANGLE_Q=width,
                allowed_T_per_pass=cap,stock_T_per_pass=total,cost_scenario=cost,
                batch_counts=counts,fixed_non_ANGLE_T=prep["toffoli"]))
    return min(cards,key=lambda a:a["cost_scenario"]),len(cards)


def verify_count(words,card):
    xs=list(batch_deltas(words,card["J"]))
    actual=[]
    for delta in xs:
        c=build_cached_prefix(delta,BITS,card["low"],card["k"],compress_output=True)
        assert c.num_qubits == card["ANGLE_Q"]
        actual.append(c.operation_statistics().num_toffoli_like)
    assert actual==card["batch_counts"]
    return len(actual)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("rows",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    target,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False))
    raw=json.loads(a.rows.read_text())
    w=d["W"].astype(float); r,b,c=w.shape; words=d["angle_words"]
    u=reconstruct_u_vectors(words[76:]/(1<<(BITS-1)),d["tree_edges"])
    f=pair.feature(u).reshape(r,b,-1)
    x=w.transpose(0,2,1)@f
    ev= [eigh(m@m.T,check_finite=False) for m in x]
    xp=np.asarray([u[:,::-1].T@m for (_,u),m in zip(ev,x)])
    trunc=[]
    prep0=heuristic_costs(76,r,b,c,BITS)
    for k in (28,27,26,24,20,16,12,8):
        xx=xp[:,:k].reshape(r*k,-1)
        err=norm(target-xx.T@xx)
        h=heuristic_costs(76,r,b,k,BITS)
        cap=math.floor(.5*(CAP/(LAM*(h["qubits"]+50))-h["toffoli"]))
        # Holds exact original circuit counts, Q and lambda except state-prep
        # footprint; actual lambda would require a new shifted one-body fit.
        trunc.append(dict(C=k,E2_Ha=err,fixed_T=h["toffoli"],
            physical_ANGLE_Q=126,scored_Q=h["qubits"]+50,
            allowed_T_per_pass=cap,UNCHANGED_T_per_pass=22691))
        print("channels",k,err,h["toffoli"],cap,flush=True)
    assert abs(trunc[0]["E2_Ha"]-raw["E2_R19_control_Ha"])<1.e-8
    assert trunc[0]["fixed_T"]==prep0["toffoli"]
    prices=[]
    for row in raw["shapes"]:
        if row["selector"]!="weighted_volume":
            continue
        idx=np.asarray(row["indices"]); b1=row["B"]
        tab=np.concatenate((words[:76],words[76:].reshape(r,b,75)[
            np.arange(r)[:,None],idx].reshape(-1,75)))
        c1=min(c,b1)
        card,n=grid(tab,r,b1,c1)
        nvalidated=verify_count(tab,card)
        price=dict(B=b1,C=c1,layouts_checked=n,
            confirmed_emitted_batches=nvalidated,**card)
        prices.append(price)
        print("rows",b1,price,flush=True)
    a.out.write_text(json.dumps(dict(gate_Ha=GATE,cap=CAP,lambda_scenario=LAM,
        seed_sha256=raw["artifact_sha256"],channel_spectral_truncation=trunc,
        stock_banked_counts_with_selected_rows=prices),indent=2)+"\n")

if __name__=="__main__":
    main()
