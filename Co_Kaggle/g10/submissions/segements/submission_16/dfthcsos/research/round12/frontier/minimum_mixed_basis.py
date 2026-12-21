"""Minimum-weight exact linear output rebase for a fixed FeMoCo split."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import evaluate_words, load_inputs
from compact_qrom import bit_table
from compact_lookup_frontier import dfs_dims, mixed_count, score_card
from prefix_dfs import build_cached_prefix, anf_coefficients, output_basis
from rebase_lookup import quotient_rebase, int_words, wrap
from check_words import check

def packed_columns(f):
    b = np.packbits(f, axis=1, bitorder="little")
    return [int.from_bytes(r.tobytes(), "little") for r in b]

def echelon_add(pivots, x):
    while x:
        k=x.bit_length()-1
        if k not in pivots:
            pivots[k]=x
            return True
        x ^= pivots[k]
    return False

def rank(x):
    p={}
    for v in x:
        echelon_add(p, v)
    return len(p)

def transform_rows(target):
    """Stable CNOT schedule applying invertible binary map target."""
    rows=list(target)
    eliminate=[]
    def add(src,dst):
        rows[dst] ^= rows[src]
        eliminate.append((src,dst))
    for j in range(len(rows)):
        i=next(i for i in range(j,len(rows)) if (rows[i]>>j)&1)
        if i!=j:
            add(i,j); add(j,i); add(i,j)
        for i in range(len(rows)):
            if i!=j and (rows[i]>>j)&1:
                add(j,i)
    assert rows==[1<<i for i in range(len(rows))]
    return eliminate[::-1]

def weighted_rebase(table, low):
    old, pair, expected = quotient_rebase(table, low)
    pair=list(pair)
    d=table.shape[1]; L=1<<low
    # Mixed signatures span over target outputs, viewed independently of
    # pure-address terms. Each mixed matrix row fits in one unsigned word.
    f=anf_coefficients(old).reshape(-1,L,d)[1:,1:].transpose(2,0,1)
    ids=[i for i in range(d) if f[i].any()]
    k=len(ids)
    assert k==expected
    if k>16:raise ValueError("fixed bounded exhaustive search supports at most 16 generators")
    gens=[packed_columns(f[i]) for i in ids]
    row=[0]*f.shape[1]
    pool=[]; prev=0
    for i in range(1,1<<k):
        gray=i^(i>>1)
        step=(gray^prev).bit_length()-1
        prev=gray
        row=[a^b for a,b in zip(row,gens[step],strict=True)]
        r=rank(row)
        pool.append(((r+1)//2,gray,r))
    chosen=[];piv={};hist={}
    for _,_,r in pool:
        hist[r]=hist.get(r,0)+1
    for c,mask,r in sorted(pool):
        if echelon_add(piv,mask):
            chosen.append((c,mask,r))
            if len(chosen)==k: break
    assert len(chosen)==k
    command=transform_rows([mask for c,mask,r in chosen])
    for a,b in command:
        s,t=ids[a],ids[b]
        old[:,t]^=old[:,s]
        pair.append((s,t))
    return old,pair,dict(mixed_dimension=k,all_nonzero_count=len(pool),mixed_rank_histogram=hist,
        original_mixed_ranks=[rank(g) for g in gens],
        selected_ranks=[r for c,m,r in chosen], new_basis_CNOTs=len(command))

def compile_words(delta,bits,low,mode):
    f=bit_table(delta,bits)
    if mode=="weighted":
        t,p,m=weighted_rebase(f,low)
    elif mode=="quotient":
        t,p,k=quotient_rebase(f,low);m=dict(mixed_dimension=k)
    else:
        t,p,m=f,[],{}
    return t,p,m

def estimate(table,bits,low,height,shape,j,mode):
    n=(len(table)-1).bit_length()
    q, overhead=dfs_dims(n,j*bits,low,height)
    ans=[];ops=0
    for d in batch_deltas(table,j):
        t,p,m=compile_words(d,bits,low,mode)
        anf=anf_coefficients(output_basis(t)[0])
        predicted=mixed_count(anf,low,height)
        if mode=="weighted":
            assert predicted==sum((r+1)//2 for r in m["selected_ranks"])
        ans.append(dict(Toffoli=int(predicted+overhead),conjugation_CX=len(p)*2,**m))
        ops+=predicted+overhead
    return score_card(shape,bits,j,int(ops),q,mode,low=low,height=height,batches=ans)

def emit(table,bits,plan,out,verify):
    out.mkdir()
    j,low,h,mode=(plan[k] for k in ("J","low","height","method"))
    np.savez_compressed(out/"submission.npz",angle_words=table)
    for k,d in enumerate(batch_deltas(table,j)):
        t,p,_=compile_words(d,bits,low,mode)
        circ=build_cached_prefix(int_words(t,bits),bits,low,h,compress_output=True)
        if p:circ=wrap(circ,p)
        assert circ.operation_statistics().num_toffoli_like==plan["batches"][k]["Toffoli"]
        assert circ.num_qubits==plan["angle_width"]
        circ.to_file(out/f"angle_k_{k}.kmb",format="kmb")
    if verify:check(out,seed=75329)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--check",action="store_true")
    args=a.parse_args();args.out.mkdir()
    with np.load(args.archive,allow_pickle=False) as d:
        table=d["actual"];bits=int(d["bits"]);w=d["w"];u=d["u"];edges=d["tree_edges"]
    shape=w.shape
    d=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                       Hsym_lower=np.zeros(u.shape[-1]*(u.shape[-1]+1)//2)))
    metrics=evaluate_words(d,table,edges,bits)
    rows=[]
    for j in (7,8,9,10,11):
        for l in (5,6):
            width,_=dfs_dims((len(table)-1).bit_length(),j*bits,l,0)
            if width>128:continue
            for mode in ("stock","quotient","weighted"):
                r=estimate(table,bits,l,0,shape,j,mode)
                rows.append(r);print(j,l,mode,r["angle_T_pass"],r["proxy_lambda52"],flush=True)
    top={m:min((x for x in rows if x["method"]==m),key=lambda x:x["proxy_lambda52"])
         for m in ("stock","quotient","weighted")}
    emit(table,bits,top["weighted"],args.out/"best-weighted",args.check)
    receipt=dict(scope="Exact fixed FeMoCo diagnostic words; no full score.",
        sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        official_e2_ha=metrics["error_2"],exact_dirty_lookup="PASS" if args.check else "not_run",
        best=top,grid=[{k:v for k,v in x.items() if k!="batches"} for x in rows])
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":main()
