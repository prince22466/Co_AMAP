"""Exact row reindexing controls on fixed grouped FeMoCo diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_x
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from compact_lookup_frontier import case,score_card,dfs_dims,configure,mixed_count
from prefix_dfs import build_cached_prefix


def orderings(u,words,bits):
    R,B,N=u.shape
    bp=bit_table(words.reshape(-1,words.shape[-1]),bits).reshape(R,B,-1)
    rng=np.random.default_rng(349)
    yield "original",np.tile(np.arange(B),(R,1))
    yield "random",np.stack([rng.permutation(B) for _ in range(R)])
    yield "lex-orbital",np.stack([np.lexsort((np.argmax(np.abs(v),axis=-1),np.argmax(np.abs(v),axis=-1)//8)) for v in u])
    yield "lex-word",np.stack([np.lexsort(v.T[::-1]) for v in words])
    def nearest(x):
        dis=np.count_nonzero(x[:,None]!=x[None,:],axis=-1)
        p=[int(np.argmin(dis.sum(axis=-1)))]
        for _ in range(B-1):
            c=dis[p[-1]].copy()
            c[p]=np.iinfo(c.dtype).max
            p.append(int(np.argmin(c)))
        return p
    yield "Hamming-path",np.stack([nearest(v) for v in bp])


def run(path,case_js):
    shape,bits,w,g,err,metrics=case(path)
    R,B,C=shape
    g2=g[76:].reshape(R,B,-1)
    with np.load(path,allow_pickle=False) as d: u,weight=d["u"],d["w"]
    n=(len(g)-1).bit_length()
    x=reconstruct_x(u,weight)
    results=[]
    for label,idx in orderings(u,g2,bits):
        uu,ww=u[np.arange(R)[:,None],idx],weight[np.arange(R)[:,None],idx]
        np.testing.assert_allclose(x,reconstruct_x(uu,ww),atol=2e-12,rtol=0.)
        new=np.concatenate((g[:76],g2[np.arange(R)[:,None],idx].reshape(R*B,-1)))
        for j in case_js:
            l,k=6,0
            q,over=dfs_dims(n,bits*j,l,k)
            if q>128: continue
            t=0
            for batch in batch_deltas(new,j):
                fa=anf_coefficients(output_basis(bit_table(batch,bits))[0])
                t+=over+mixed_count(fa,l,k)
            rec=dict(arm=label,shape=list(shape),bits=bits,E2_ha=metrics["error_2"],
                     parent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     **score_card(shape,bits,j,t,q,"row-order DFS",low_split=l,prefix_bits=k))
            results.append((rec,new))
    ordered=sorted(results,key=lambda y:y[0]["proxy_lambda52"])
    r,table=ordered[0]
    t,q=0,0
    for b in batch_deltas(table,r["J"]):
        c=build_cached_prefix(b,bits,r["low_split"],r["prefix_bits"],compress_output=True)
        t+=c.operation_statistics().num_toffoli_like
        q=max(q,c.num_qubits)
    assert (t,q)==(r["angle_T_pass"],r["angle_width"])
    return dict(archive=path.parent.name+"/"+path.name,best=r,all=[x[0] for x in ordered],
                emitter_count_parity=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10",type=Path,required=True)
    p.add_argument("--cases",type=Path,nargs="+",required=True)
    p.add_argument("--J",type=int,nargs="+",default=[3,5,7])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    configure(a.g10)
    r=[]
    for case_path in a.cases:
        r.append(run(case_path,a.J))
        print(json.dumps(r[-1]["best"]),flush=True)
        a.out.write_text(json.dumps(r,indent=2)+"\n")
