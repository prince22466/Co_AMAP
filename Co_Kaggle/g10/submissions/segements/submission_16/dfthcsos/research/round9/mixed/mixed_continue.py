"""Matched R24/b6 FeMoCo controls: continuous proposals and exact mixed-grid polish."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from compact_lookup_frontier import case, mixed_count, dfs_dims, score_card
from prefix_dfs import build_cached_prefix
from compact_integer import chart, group_value_gradient, exact_loss
from quantized_pursuit import read_target, quantize, fit_block

BITS=6
MOD=1<<BITS
UNIT=np.pi/(1<<(BITS-1))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def from_proposal(u, e, stride):
    # Quantize against each native column width directly. Sequential use of
    # rint at b6 and again at b4 introduces avoidable double-rounding bias.
    theta=native_angles(u,e)
    return (np.rint(theta/(UNIT*stride)).astype(np.int64)*stride)%MOD

def native_angles(u,e):
    v=u.copy()
    th=np.zeros((len(u),len(e)))
    for k in range(len(e)-1,-1,-1):
        p,q=e[k]
        th[:,k]=np.arctan2(v[:,q],v[:,p])
        v[:,p]=np.hypot(v[:,p],v[:,q])
        v[:,q]=0
    return th

def polish(t,pair,e,words,w,stride,sweeps):
    words=words.copy()
    w=w.copy()
    u,_=chart(words.reshape(-1,words.shape[-1])*UNIT,e,pair.n)
    u=u.reshape(*words.shape[:-1],pair.n)
    z=w.transpose(0,2,1)@pair.feature(u)
    trace=[{"sweep":-1,"E2":exact_loss(t,pair,u,w)}]
    residual=t.copy()
    for x in z:
        residual-=x.T@x
    for s in range(sweeps):
        accepted={}
        for g in range(len(words)):
            residual+=z[g].T@z[g]
            g0,gw,gx=fit_block(residual,pair.feature(u[g]),w.shape[2])
            best_word,best_u=words[g],u[g]
            name="refit_only"
            _,gradient=group_value_gradient(words[g]*UNIT,pair,e,gw,residual)
            # Derivative in integer coordinates, angle = native integer * stride * UNIT.
            ng=gradient*stride
            proposal=[]
            if np.any(ng):
                for step in (1,2,4,8):
                    proposal.append((f"joint_{step}",np.rint(-step*ng/np.max(np.abs(ng))).astype(np.int64)))
                row=np.arange(len(ng))
                k=np.argmax(np.abs(ng),axis=1)
                d=np.zeros_like(words[g]); d[row,k]=-np.sign(ng[row,k]).astype(np.int64)
                proposal.append(("per_row_1",d))
                d=np.zeros_like(words[g]); k=np.unravel_index(np.argmax(np.abs(ng)),ng.shape)
                d[k]=-int(np.sign(ng[k]))
                proposal.append(("single_1",d))
            for label,d in proposal:
                v=(words[g]+d*stride)%MOD
                vu,_=chart(v*UNIT,e,pair.n)
                score,ww,xx=fit_block(residual,pair.feature(vu),w.shape[2])
                if score>g0+1e-12:
                    g0,gw,gx,best_word,best_u,name=score,ww,xx,v,vu,label
            old=2*np.sum((z[g]@residual)*z[g])-np.square(z[g]@z[g].T).sum()
            if g0+1e-10<old:
                gx=z[g]
                name="keep_conditioning_guard"
            else:
                words[g],u[g],w[g]=best_word,best_u,gw
                z[g].fill(0)
                z[g,:len(gx)]=gx
            residual-=gx.T@gx
            accepted[name]=accepted.get(name,0)+1
        np.testing.assert_equal(words % stride,0)
        error=float(np.linalg.norm(residual))
        np.testing.assert_allclose(error,exact_loss(t,pair,u,w),atol=5e-10,rtol=5e-10)
        if error>trace[-1]["E2"]+1e-9:
            raise ArithmeticError("An exact sweep increased residual")
        tick={"sweep":s,"E2":error,"accepted":accepted}
        trace.append(tick); print(json.dumps(tick),flush=True)
    return words,u,w,trace

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,required=True)
    a.add_argument("--early",type=Path,required=True)
    a.add_argument("--early-receipt",type=Path,required=True)
    a.add_argument("--proposal",type=Path)
    a.add_argument("--sweeps",type=int,default=4)
    a.add_argument("--out",type=Path,required=True)
    x=a.parse_args()
    x.out.mkdir(exist_ok=False,parents=True)
    t,pair,e=read_target(x.source)
    cfg=json.loads(x.early_receipt.read_text())
    idx=np.asarray(cfg["coarse_columns"],dtype=int)
    stride=np.ones(len(e),dtype=np.int64)
    stride[idx]=int(cfg["stride"])
    assert sha(x.early)==cfg["archive_sha256"]
    with np.load(x.early,allow_pickle=False) as d:
        assert int(d["bits"])==BITS
        np.testing.assert_equal(e,d["tree_edges"])
        words=d["words"];w=d["w"]
    np.testing.assert_equal(words%stride,0)
    # Chart parity with unchanged repo quantizer for uniform-grid inputs.
    with np.load(x.early,allow_pickle=False) as d:
        flat=d["u"].reshape(-1,pair.n)
        ref,_=quantize(flat,e,BITS)
        ours=from_proposal(flat,e,np.ones_like(stride))
        np.testing.assert_equal(ref,ours)
    init=None
    if x.proposal is not None:
        with np.load(x.proposal,allow_pickle=False) as d:
            u0,w=d["U"],d["W"]
            chart_angles=d["angles"] if "angles" in d.files else None
        init=exact_loss(t,pair,u0,w)
        words=(from_proposal(u0.reshape(-1,pair.n),e,stride).reshape(words.shape)
               if chart_angles is None else
               (np.rint(chart_angles/(UNIT*stride)).astype(np.int64)*stride)%MOD)
        np.testing.assert_equal(words%stride,0)
    words,u,w,trace=polish(t,pair,e,words,w,stride,x.sweeps)
    archive=x.out/"diagnostic_seed.npz"
    np.savez_compressed(archive,words=words,u=u,w=w,bits=BITS,tree_edges=e)
    shape,bits,_,actual,_,m=case(archive)
    np.testing.assert_allclose(m["error_2"],trace[-1]["E2"],rtol=0,atol=2e-10)
    np.testing.assert_equal(actual[76:,idx]%stride[idx],0)
    j=7;l=6;k=0;n=(len(actual)-1).bit_length()
    width,fix=dfs_dims(n,j*bits,l,k)
    counts=[]
    for b in batch_deltas(actual,j):
        tab=anf_coefficients(output_basis(bit_table(b,bits))[0])
        predicted=fix+mixed_count(tab,l,k)
        circ=build_cached_prefix(b,bits,l,k,compress_output=True)
        assert circ.operation_statistics().num_toffoli_like==predicted and circ.num_qubits==width
        counts.append(predicted)
    d={"scope":"R24/b6 fixed FeMoCo word-only chemistry plus exact emitted dry-run lookup counts. Not a full score.",
       "mode":cfg["mode"],"coarse_columns":idx.tolist(),"coarse_stride":int(cfg["stride"]),
       "early_sha256":sha(x.early),"proposal_sha256":sha(x.proposal) if x.proposal is not None else None,
       "continuous_proposal_E2":init,"trajectory":trace,
       "metrics":m,"archive_sha256":sha(archive),"batch_toffoli":counts,
       "lookup":score_card(shape,bits,j,sum(counts),width,"emitter-checked ANF DFS",low_split=l,prefix_bits=k)}
    (x.out/"receipt.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(x.out.name,m["error_2"],sum(counts),flush=True)

if __name__=="__main__":
    main()
