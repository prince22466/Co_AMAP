"""Rebase FeMoCo ANGLE outputs in the mixed-address quotient and check exact XOR."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import register_layout
from dfthcsos.verify import load_inputs, evaluate_words
from compact_qrom import bit_table
from compact_lookup_frontier import score_card, dfs_dims, mixed_count
from prefix_dfs import anf_coefficients, output_basis, build_cached_prefix
from check_words import check


def quotient_rebase(rows: np.ndarray, l: int):
    """Eliminate dependent mixed signatures, retaining pure terms in each output."""
    f = anf_coefficients(rows)
    flat = f.reshape(-1, 1 << l, f.shape[1])[1:, 1:, :].reshape(-1, f.shape[1])
    v = np.packbits(flat.T, axis=1, bitorder="little")
    basis, pairs = {}, []
    t = rows.copy()
    # Pivot on each original physical word bit at most once.
    # Every elimination references only original retained independent columns.
    for j, pj in enumerate(v):
        x = int.from_bytes(pj.tobytes(), "little")
        mask = 1 << j
        while x:
            k = x.bit_length()
            if k not in basis:
                basis[k] = (x, mask)
                break
            b, m = basis[k]
            x ^= b
            mask ^= m
        if not x:
            sources = [i for i in range(j) if (mask >> i) & 1]
            for i in sources:
                t[:, j] ^= rows[:, i]
                pairs.append((i, j))
    return t, pairs, len(basis)


def int_words(rows, bits):
    return rows.reshape(len(rows), -1, bits) @ (1 << np.arange(bits))


def wrap(circuit, pairs):
    """Conjugate a rebased XOR circuit by exactly its public-output CX basis."""
    flat = [str(x) for w in register_layout([circuit]).words for x in w]
    prepend = [f"CX {flat[i]} {flat[j]}" for i, j in pairs]
    buf = io.StringIO()
    circuit.to_file(buf, format="kmx")
    lines = buf.getvalue().splitlines()
    at = max((i for i,x in enumerate(lines) if x.startswith("REGISTER ")), default=-1)+1
    return km.Circuit("\n".join(lines[:at]+prepend+lines[at:]+prepend[::-1])+"\n")


def plan(table, bits, shape):
    n = (len(table)-1).bit_length()
    best_configs = []
    for j in range(1, min(75, (128-n-2)//bits)+1):
        configs = []
        for l in range(1,min(6,n-1)+1):
            for k in range(n-l+1):
                q,h=dfs_dims(n,j*bits,l,k)
                if q<=128: configs.append((l,k,q,h))
        if not configs: continue
        bs = [bit_table(d,bits) for d in batch_deltas(table,j)]
        stock = [anf_coefficients(output_basis(t)[0]) for t in bs]
        factored = {(i,l):anf_coefficients(output_basis(quotient_rebase(t,l)[0])[0])
                    for l in {c[0] for c in configs} for i,t in enumerate(bs)}
        winner = {"stock":None,"quotient":None,"mixed_by_batch":None}
        tc = []
        for l,k,q,overhead in configs:
            cc = [[mixed_count(f,l,k)+overhead,
                   mixed_count(factored[i,l],l,k)+overhead] for i,f in enumerate(stock)]
            tc.append((l,k,q,cc))
            for ix,label in enumerate(("stock","quotient")):
                options=[dict(low=l,prefix=k,method=label,T=v[ix],Q=q) for v in cc]
                r=score_card(shape,bits,j,sum(x["T"] for x in options),q,label,layout=options)
                if winner[label] is None or r["proxy_lambda52"]<winner[label]["proxy_lambda52"]:
                    winner[label]=r
        for limit in sorted({c[2] for c in tc}):
            options = []
            for slot in range(len(bs)):
                best = min((int(cc[slot][ix]),q,l,k,label) for l,k,q,cc in tc if q<=limit
                           for ix,label in enumerate(("stock","quotient")))
                t,q,l,k,label = best
                options.append(dict(low=l,prefix=k,method=label,T=t,Q=q))
            r=score_card(shape,bits,j,sum(c["T"] for c in options),max(c["Q"] for c in options),
                         "mixed_by_batch",layout=options)
            if winner["mixed_by_batch"] is None or r["proxy_lambda52"]<winner["mixed_by_batch"]["proxy_lambda52"]:
                winner["mixed_by_batch"]=r
        best_configs.append(dict(J=j,configs=len(configs),**winner))
        print(j,*(f"{label}:{r['angle_T_pass']}T/Q{r['angle_width']}/{r['proxy_lambda52']/1e6:.3f}M"
                  for label,r in winner.items()),flush=True)
    return best_configs


def emit(table,bits,plan,out):
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"submission.npz",angle_words=table)
    slots=[]
    for i,(delta,v) in enumerate(zip(batch_deltas(table,plan["J"]),plan["layout"],strict=True)):
        if v["method"]=="quotient":
            rows,pairs,rank=quotient_rebase(bit_table(delta,bits),v["low"])
            chosen=int_words(rows,bits)
        else:
            chosen,pairs,rank=delta,[],None
        c=build_cached_prefix(chosen,bits,v["low"],v["prefix"],compress_output=True)
        if pairs:
            c=wrap(c,pairs)
        t,q=int(c.operation_statistics().num_toffoli_like),int(c.num_qubits)
        assert (t,q)==(v["T"],v["Q"])
        slots.append(dict(slot=i,toffoli=t,qubits=q,extra_rebase_CX=len(pairs)*2,mixed_signature_rank=rank))
        c.to_file(out/f"angle_k_{i}.kmb",format="kmb")
    check(out,seed=61742)
    return slots


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("archive",type=Path)
    a.add_argument("out",type=Path)
    p=a.parse_args(); p.out.mkdir(parents=True,exist_ok=False)
    with np.load(p.archive,allow_pickle=False) as d:
        table=d["actual"]
        bits=int(d["bits"])
        w=d["w"]; u=d["u"]; edges=d["tree_edges"]
    shape=w.shape; n=u.shape[-1]
    d=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                       Hsym_lower=np.zeros(n*(n+1)//2)))
    met=evaluate_words(d,table,edges,bits)
    plans=plan(table,bits,shape)
    best=min((r["mixed_by_batch"] for r in plans),key=lambda p:p["proxy_lambda52"])
    r=dict(scope="fixed FeMoCo diagnostic words only; no full score",
           input_sha256=hashlib.sha256(p.archive.read_bytes()).hexdigest(),
           chemistry=dict(E2_Ha=met["error_2"],one_body="diagnostic zero offsets"),
           official_30x_cost_threshold=111853319.61051792,
           best=best,best_stock=min((r["stock"] for r in plans),key=lambda p:p["proxy_lambda52"]),
           best_quotient=min((r["quotient"] for r in plans),key=lambda p:p["proxy_lambda52"]),
           grid=plans)
    (p.out/"receipt.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    r["emitted"]=emit(table,bits,best,p.out/"best")
    r["exact_semantics"]="PASS all addresses including pads; random dirty words; forward and undo"
    (p.out/"receipt.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
