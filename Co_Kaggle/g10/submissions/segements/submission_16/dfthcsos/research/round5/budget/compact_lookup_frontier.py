"""Static exact ANGLE lookup/cost sweep on fixed FeMoCo chemistry controls.

Word tables are assembled from the decoded two-body grid plus diagnostic
one-body eigenvectors recomputed from the same FeMoCo h1-prime, with the
unoptimized native offsets explicitly zero. This is not a candidate or
full score. Fractions use an explicit lambda scenario, not the surrogate
Hamiltonian's nonphysical normalization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, reconstruct_x
from dfthcsos.verify import load_inputs, evaluate_words, passes_accuracy
from angle_gauge import gauge_words
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from prefix_dfs import build_cached_prefix
from quantized_pursuit import quantize
from resource_budget import configure, split_counts
from envelope import TARGET, LAM_FLOOR, prep


def stack_cost(shape,bits,j,width):
    R,B,C = shape
    t,p,s,it = prep(R,B,C,bits)
    m=SpinFreeData_V1(R,B,C,76,10,bits)
    o,i=m.outer_state_prep_qubit_cost(),m.inner_state_prep_qubit_cost()
    official=(m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations(),
              o["persistent"]+i["persistent"],max(o["temporary"],i["temporary"]),i["temporary"])
    assert official==(t,p,s,it), (shape,bits,official,(t,p,s,it))
    n=(76+R*B-1).bit_length()
    assert n+j*bits<=width<=128, (shape,bits,j,width)
    q=p+j*bits+max(s,width-n-j*bits)
    return t,q,it


def dfs_dims(n,d,l,k):
    h=n-l
    rem=h-k
    L,M,P=1<<l,1<<rem,1<<k
    width=n+d+(L-1-l)+(M-1 if k else M-1-rem)+max(0,k-1)+2
    fixed=(L-1-l)+(M-1-rem)+(P-1)*(M-1)+(P-1-k)
    return width,fixed


def mixed_count(f,l,k):
    n=(f.shape[0]-1).bit_length()
    rem=n-l-k
    L,M,P=1<<l,1<<rem,1<<k
    # Pair two rank-one mixed terms per Toffoli. Cache ANDs are counted
    # separately; pure univariate terms and all output similarity gates
    # are tracked by the original exact compiler but add no Toffolis.
    blocks=f.reshape(P,M,L,-1)
    packed=np.packbits(blocks[:,:,1:,:].transpose(0,3,1,2),axis=-1,bitorder="little")
    if L<=64:
        # np.packbits gives at most eight bytes. Fill out small splits
        # and reinterpret as machine words to avoid a Python byte loop.
        if packed.shape[-1]<8:
            packed=np.pad(packed,((0,0),(0,0),(0,0),(0,8-packed.shape[-1])))
        word=packed.view("<u8")[...,0]
    else:
        raise ValueError("Physical width rules out this low split")
    total=0
    for p in range(P):
        for row in word[p]:
            basis={}
            for v in row[1 if p==0 else 0:].tolist():
                while v:
                    q=v.bit_length()
                    if q not in basis:
                        basis[q]=v
                        break
                    v^=basis[q]
            total+=(len(basis)+1)//2
    return total


def self_test():
    rng=np.random.default_rng(998)
    for n_bits,rows,width,bits in ((3,7,3,4),(4,16,5,4),(6,60,8,5)):
        for l in range(1,n_bits):
            for k in range(n_bits-l+1):
                d=rng.integers(0,1<<bits,(rows,width),dtype=np.int64)
                d[1::4,:]=0
                d[:,-1]=d[:,0]
                q,over=dfs_dims(n_bits,bits*width,l,k)
                if q>128: continue
                f=anf_coefficients(output_basis(bit_table(d,bits))[0])
                t=mixed_count(f,l,k)+over
                c=build_cached_prefix(d,bits,l,k,compress_output=True)
                assert q==c.num_qubits and t==c.operation_statistics().num_toffoli_like, (l,k,t,q)
    print("static DFS counts match 34 allowed emitter geometry/evidence cases",flush=True)


def case(path):
    with np.load(path,allow_pickle=False) as d:
        u,w,bits,words,edges=(d[k] for k in ("u","w","bits","words","tree_edges"))
    n=u.shape[-1]
    bits=int(bits)
    assert n==76
    inputs=load_inputs({"U":u,"W":w,"H2_I":w.sum(axis=1),"H1_I":np.array(0.),
                        "Hsym_lower":np.zeros(n*(n+1)//2)})
    ref=inputs.ref
    h1=build_h1_prime(ref["h1_thc"],inputs.S,inputs.beta_1,ref["electrons"],inputs.W,
                      reconstruct_x(u,w))
    d,eig=np.linalg.eigh(h1)
    first,_=quantize(eig.T,edges,bits)
    table=np.concatenate((first,words.reshape(-1,n-1)))
    gauge,e=gauge_words(table,edges,bits)
    m=evaluate_words(inputs,gauge,edges,bits)
    return w.shape,bits,table,gauge,e,m


def score_card(shape,bits,j,t,width,method,**extra):
    fixed,q,it=stack_cost(shape,bits,j,width)
    total=fixed+2*t
    cap=lambda scenario: math.floor(.5*(TARGET/(scenario*q)-fixed))
    return dict(method=method,J=j,angle_width=width,angle_T_pass=t,total_T=total,total_Q=q,inner_temp=it,
                cap_at_lambda52=cap(52.),cap_at_lambda_floor=cap(LAM_FLOOR),
                required_lambda_max=TARGET/(total*q),proxy_lambda52=52.*total*q,**extra)


def run(path,case_js):
    shape,bits,w,g,err,metrics=case(path)
    n=(len(g)-1).bit_length()
    best_raw,best_g=[],[]
    for table,records in ((w,best_raw),(g,best_g)):
        for j in case_js:
            if not (1<=j<=75 and n+j*bits+2<=128): continue
            configs=[]
            for l in range(1,min(6,n-1)+1):
                for k in range(n-l+1):
                    q,over=dfs_dims(n,bits*j,l,k)
                    if q<=128: configs.append((l,k,q,over))
            counts=np.array([o*math.ceil(75/j) for _,_,_,o in configs],dtype=np.int64)
            for batch in batch_deltas(table,j):
                fa=anf_coefficients(output_basis(bit_table(batch,bits))[0])
                for i,(l,k,_,_) in enumerate(configs):
                    counts[i]+=mixed_count(fa,l,k)
            for t,(l,k,q,_) in zip(counts,configs):
                records.append(score_card(shape,bits,j,int(t),q,"DFS",low_split=l,prefix_bits=k))
            for k,extra,t in split_counts(table,bits,j):
                records.append(score_card(shape,bits,j,t,n+j*bits+extra,"Gray",prefix_split=k))
    sorter=lambda a:a["proxy_lambda52"]
    best_g.sort(key=sorter)
    best_raw.sort(key=sorter)
    g_geo={}
    for row in best_g:
        g_geo.setdefault((row["J"],row["method"]),row)
    # Materialize the exact best DFS geometry in memory for emitter parity.
    r=next(c for c in best_g if c["method"]=="DFS")
    t,q=0,0
    for batch in batch_deltas(g,r["J"]):
        c=build_cached_prefix(batch,bits,r["low_split"],r["prefix_bits"],compress_output=True)
        t+=c.operation_statistics().num_toffoli_like
        q=max(q,c.num_qubits)
    assert (t,q)==(r["angle_T_pass"],r["angle_width"])
    valid=passes_accuracy(metrics)
    assert not valid, "Unexpected acceptance: finish explicit candidate promotion before further work"
    row=dict(input=path.name,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             shape=shape,bits=bits,rows=len(g),word_scope="two-body actual; unoptimized zero-offset one-body control",
             gauge_align=err,E2_ha=metrics["error_2"],word_gate=valid,best_raw=best_raw[0],
             best_gauged_per_method_and_batch=list(g_geo.values()),best_gauged=best_g[0],
             emitter_parity_on_best_gauged_DFS={"pass":True,"angle_T_pass":t,"angle_width":q})
    print(json.dumps(row,allow_nan=False),flush=True)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10",type=Path)
    p.add_argument("--cases",type=Path,nargs="+")
    p.add_argument("--out",type=Path)
    p.add_argument("--J",type=int,nargs="+",default=[3,5,7,9,13,16,18,19])
    p.add_argument("--selftest",action="store_true")
    a=p.parse_args()
    if a.selftest:
        self_test()
    if a.cases:
        if a.g10 is None:
            p.error("--g10 required for FeMoCo controls")
        configure(a.g10)
        res=[]
        for path in a.cases:
            res.append(run(path,a.J))
            a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
