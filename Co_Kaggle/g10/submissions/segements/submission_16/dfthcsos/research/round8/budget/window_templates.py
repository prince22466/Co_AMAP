"""Fixed FeMoCo compact word-table probe with shared low-address patterns.

This is a finite window-template *distortion experiment*, not a circuit
submission or a bound on all possible structured FeMoCo factorizations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words, passes_accuracy
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from compact_lookup_frontier import case, dfs_dims, mixed_count, score_card
from prefix_dfs import build_cached_prefix
from shannon_lookup import setup, windows, counts as shannon_counts

J,L=7,6

def template_path(data, live, max_k):
    """Farthest aggregate medoid, trained jointly across a lane's train windows."""
    # For each observed (possibly partial) block, allow assignment to a
    # prototype or its complement. Inactive portion is irrelevant to fitting.
    patterns=np.unique(data[ live.all(axis=1)], axis=0)
    if len(patterns)==0:
        patterns=np.zeros((1,data.shape[1]),dtype=bool)
    # A template and its complement define the same family. Canonicalize.
    patterns=np.unique(patterns ^ patterns[:,:1],axis=0)
    patterns=patterns[patterns.any(axis=1)]
    patterns=np.concatenate((np.zeros((1,data.shape[1]),dtype=bool),patterns))
    mismatch=np.count_nonzero((data[:,None,:]^patterns[None,:,:]) & live[:,None,:],axis=2)
    complemented=(2*mismatch)>live.sum(axis=1)[:,None]
    cost=np.minimum(mismatch,live.sum(axis=1)[:,None]-mismatch)
    best=cost[:,0].copy()
    selected=[0]
    prev=np.argmin(cost[:,:1],axis=1)
    result=[(patterns[prev]^complemented[np.arange(len(data)),prev,None]) & live]
    for _ in range(max_k):
        score=np.maximum(0,best[:,None]-cost).sum(axis=0)
        score[selected]=-1
        q=int(score.argmax())
        if score[q]>=0:
            selected.append(q)
            best=np.minimum(best,cost[:,q])
        dest=np.array(selected)[np.argmin(cost[:,selected],axis=1)]
        result.append((patterns[dest]^complemented[np.arange(len(data)),dest,None]) & live)
    return result

def project(words,bits,lock_bits,max_k):
    n,c=words.shape; W=1<<L; H=(n+W-1)//W
    out=np.repeat(words[None,...],max_k+1,axis=0)
    if np.any((words>>(bits-1)&1)!=(words>>(bits-2)&1)):
        raise ValueError("Measured reference is not in the lossless two-top-bit gauge")
    for lane in range(J):
        cols=np.arange(lane,c,J)
        length=len(cols)
        original=np.pad(words[:,cols].T,((0,0),(0,H*W-n))).reshape(length*H,W)
        live=np.broadcast_to(np.arange(H*W)<n,(length,H*W)).reshape(length*H,W)
        for bit in lock_bits:
            tab=template_path((original>>bit&1).astype(bool),live,max_k)
            return_bits=np.asarray(tab,dtype=np.int64).reshape(max_k+1,length,H*W)[:,:,:n].transpose(0,2,1)
            mask=1<<bit
            out[:,:,cols]=(out[:,:,cols]&~mask)|(return_bits<<bit)
            if bit==bits-2:
                mask=1<<(bits-1)
                out[:,:,cols]=(out[:,:,cols]&~mask)|(return_bits<<(bits-1))
    return out

def resource_rows(table,bits,shape,compile=False):
    n=(len(table)-1).bit_length()
    configs=[("DFS",0)]
    configs += [("Shannon",k) for k in (1,2,3) if n-L>=k]
    deltas=batch_deltas(table,J)
    rows=[]
    for method,k in configs:
        ts,qs=[],[]
        for d in deltas:
            if method == "DFS":
                q,cache=dfs_dims(n,J*bits,L,k)
                if q>128: break
                f=anf_coefficients(output_basis(bit_table(d,bits))[0])
                t=cache+mixed_count(f,L,k)
                if compile:
                    circ=build_cached_prefix(d,bits,L,k,compress_output=True)
                    assert (t,q)==(circ.operation_statistics().num_toffoli_like,circ.num_qubits)
            else:
                _,truth,_=setup(d,bits)
                q,t=shannon_counts(n,truth.shape[1],k,L,windows(truth,n,k))
                if q>128: break
            qs.append(q);ts.append(t)
        if len(ts)==len(deltas):
            rows.append(score_card(shape,bits,J,sum(ts),max(qs),method,low=L,prefix=k))
    return rows

def metrics_reader(path):
    with np.load(path,allow_pickle=False) as d:
        u,w,edges=d["u"],d["w"],d["tree_edges"]
    n=u.shape[-1]
    inputs=load_inputs({"U":u,"W":w,"H2_I":w.sum(axis=1),"H1_I":np.array(0.),
                        "Hsym_lower":np.zeros(n*(n+1)//2)})
    return inputs,edges

def run(path,ks,max_eval=10):
    shape,bits,_,g,err,m0=case(path)
    inputs,edges=metrics_reader(path)
    starts=resource_rows(g,bits,shape)
    hist=[dict(label="native",k=None,fraction_bits_changed=0.,fraction_words_changed=0.,e2_ha=m0["error_2"],resources=starts)]
    max_k=max(ks)
    for mode,mask in (("low2",range(2)),("all",range(bits-1))):
        tables=project(g,bits,mask,max_k)
        n_eval=0
        for k in ks:
            w=tables[k]
            assert np.all((w>>(bits-1)&1)==(w>>(bits-2)&1))
            resources=resource_rows(w,bits,shape,compile=mode=="all" and k in (0,1))
            xor=g^w
            changed=sum(np.count_nonzero(xor>>b&1) for b in range(bits))
            max_e=np.max(np.minimum((w-g)%(1<<bits),(g-w)%(1<<bits)))
            e2=None
            if n_eval<max_eval:
                m=evaluate_words(inputs,w,edges,bits)
                e2=m["error_2"]
                n_eval+=1
            r=dict(label=mode,k=k,fraction_words_changed=float(np.mean(w!=g)),
                   fraction_bits_changed=changed/g.size/bits, max_tick_shift=int(max_e),e2_ha=e2,resources=resources)
            hist.append(r)
            short={k:r[k] for k in ("label","k","fraction_words_changed","fraction_bits_changed","e2_ha")}
            short["forwardT"]=[(x["method"],x["prefix"],x["angle_T_pass"],x["cap_at_lambda52"]) for x in resources]
            print(json.dumps(short),flush=True)
    return dict(shape=list(shape),bits=bits,rows=len(g),archive_name=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope=__doc__, gauge_alignment_max=err, rows_by_variant=hist)

def selftest():
    rng=np.random.default_rng(16)
    b=rng.random(64)>.5
    x=np.array([b,~b,b,np.zeros(64,dtype=bool)])
    live=np.ones_like(x)
    a=template_path(x,live,3)
    np.testing.assert_array_equal(a[1],x)
    loss=np.array([np.sum(v!=x) for v in a]); assert np.all(loss[1:]<=loss[:-1])
    live[-1,11:]=False
    assert not template_path(x,live,1)[-1][-1,11:].any()
    print("PASS: known complementary dictionary is recovered; padded bits are zero.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--templates",type=int,nargs="+",default=[0,1,2,3,4,6,8])
    p.add_argument("--selftest",action="store_true")
    p.add_argument("paths",type=Path,nargs="*")
    a=p.parse_args()
    if a.selftest:
        selftest()
    else:
        results=[]
        for path in a.paths:
            print("CASE",path.name,flush=True)
            results.append(run(path,a.templates))
            a.out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
