"""Bounded low-weight output rebase for large fixed FeMoCo mixed signatures."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import load_inputs, evaluate_words
from compact_qrom import bit_table
from compact_lookup_frontier import score_card, dfs_dims, mixed_count
from prefix_dfs import anf_coefficients, output_basis, build_cached_prefix
from rebase_lookup import quotient_rebase, int_words, wrap
from minimum_mixed_basis import echelon_add, packed_columns, rank, transform_rows
from check_words import check


def bounded(table,low,order):
    t,ops,expected=quotient_rebase(table,low)
    ops=list(ops)
    f=anf_coefficients(t).reshape(-1,1<<low,t.shape[1])[1:,1:].transpose(2,0,1)
    ids=[j for j in range(len(f)) if f[j].any()]
    assert len(ids)==expected
    gens=[packed_columns(f[j]) for j in ids]
    pivots={};cost=[];moves=[]; trace=[]
    old_ranks=[rank(g) for g in gens]
    def include(v,mask):
        r=rank(v)
        cost.append(((r+1)//2,mask,r))
    for j,g in enumerate(gens):
        include(g,1<<j)
    widths=range(min(order,len(gens))+1)
    for l in widths:
        if l>=2:
            for ix in combinations(range(len(gens)),l):
                rows=gens[ix[0]].copy()
                for j in ix[1:]:
                    g=gens[j]
                    rows=[a^b for a,b in zip(rows,g,strict=True)]
                include(rows,sum(1<<j for j in ix))
        if l==0:continue
        pivots={}; chosen=[]
        for c,mask,r in sorted(cost):
            if echelon_add(pivots,mask):
                chosen.append((c,mask,r))
                if len(chosen)==len(gens):break
        assert len(chosen)==len(gens)
        trace.append(dict(order=l,offered=len(cost),mixed_toffoli=sum(c for c,_,_ in chosen)))
    if not gens:chosen=[]
    for a,b in transform_rows([v for _,v,_ in chosen]):
        s,d=ids[a],ids[b]
        t[:,d]^=t[:,s]
        moves.append((s,d))
    ops+=moves
    return t,ops,dict(mixed_dimension=len(gens),old_ranks=old_ranks,
          chosen_ranks=[r for _,_,r in chosen],trace=trace,new_basis_CX=len(moves))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--j",type=int,default=8);p.add_argument("--low",type=int,default=6)
    p.add_argument("--order",type=int,default=3);p.add_argument("--check",action="store_true")
    x=p.parse_args()
    x.out.mkdir()
    with np.load(x.archive,allow_pickle=False) as dat:d=dict(dat)
    a=d["actual"];b=int(d["bits"]);w=d["w"];u=d["u"];e=d["tree_edges"]
    q,fixed=dfs_dims((len(a)-1).bit_length(),x.j*b,x.low,0)
    assert q<=128
    scope=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(u.shape[-1]*(u.shape[-1]+1)//2)))
    e2=evaluate_words(scope,a,e,b)["error_2"]
    np.savez_compressed(x.out/"submission.npz",angle_words=a)
    receipts=[]
    for i,delta in enumerate(batch_deltas(a,x.j)):
        table=bit_table(delta,b)
        t,ops,r=bounded(table,x.low,x.order)
        counts=[line["mixed_toffoli"]+fixed for line in r["trace"]]
        base=counts[0] if counts else fixed
        calc=counts[-1] if counts else fixed
        actual=mixed_count(anf_coefficients(output_basis(t)[0]),x.low,0)+fixed
        assert actual==calc,(i,actual,calc,r)
        c=wrap(build_cached_prefix(int_words(t,b),b,x.low,0,compress_output=True),ops)
        assert c.operation_statistics().num_toffoli_like==actual and c.num_qubits==q
        c.to_file(x.out/f"angle_k_{i}.kmb",format="kmb")
        receipts.append(dict(batch=i,quotient_T=base,new_T=actual,Q=q,**r))
        print(i,base,counts,r["mixed_dimension"],flush=True)
    if x.check:check(x.out,seed=52144)
    snap=lambda t:score_card(w.shape,b,x.j,t,q,"bounded mixed basis")
    res=dict(input_sha256=hashlib.sha256(x.archive.read_bytes()).hexdigest(),
        scope="Fixed FeMoCo lookup only, not a full submission score",
        E2_Ha=e2,Q=q,J=x.j,control=snap(sum(r["quotient_T"] for r in receipts)),
        result=snap(sum(r["new_T"] for r in receipts)),batches=receipts,
        lookup_exact="PASS" if x.check else "not run")
    (x.out/"receipt.json").write_text(json.dumps(res,indent=2)+"\n")
    print("Final exact",res["control"]["angle_T_pass"],res["result"]["angle_T_pass"],flush=True)

if __name__=="__main__":main()
