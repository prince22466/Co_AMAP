"""Emit exact CNOT-conjugated fixed FeMoCo circuits at retained Toffoli/Q budgets."""
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.circuits import read_circuit_family,register_layout
from dfthcsos.example_submission.angle_k_reference_circuit import load_angle_words
from compact_lookup_frontier import score_card
from check_words import check
from rebase_lookup import wrap
from function_shears import (
    BITS,J,R23,digest,packed,compose,indexbits,positions,bit_table,batch_deltas,
)


def apply(deltas,move,kind):
    j=move["delta"]
    a,b=move["a"],move["b"]
    targets=(int(move["targets"]) if "targets" in move else (1<<move["target"]))
    ks=list(indexbits(targets))
    assert a and not targets&(a|b)
    q=deltas[j].copy()
    y=bit_table(q,BITS)
    wave=compose(packed(y),a)
    rows=positions(wave,len(q))
    np.testing.assert_array_equal(rows,move["rows"])
    for k in ks:
        deltas[j][rows,k//BITS]^=1<<(k%BITS)
    if b:
        assert j+1<len(deltas)
        p=bit_table(deltas[j+1],BITS)
        zz=compose(packed(p),b)
        np.testing.assert_array_equal(rows,positions(zz,len(q)))
        for k in ks:
            deltas[j+1][rows,k//BITS]^=1<<(k%BITS)
    if "steps" in move:
        k=move["target"]
        cols=np.flatnonzero([i%J==k//BITS and i>=int(j*J+k//BITS) for i in range(75)])
        np.testing.assert_array_equal(move["steps"],[j*J+k//BITS] if kind=="paired" else cols)
    return list((j,m,k) for k in ks for m in indexbits(a))+list(
                (j+1,m,k) for k in ks for m in indexbits(b))



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=Path);p.add_argument("base",type=Path)
    p.add_argument("new",type=Path);p.add_argument("research",type=Path)
    p.add_argument("arm",choices=("paired","suffix","multi"));p.add_argument("out",type=Path)
    a=p.parse_args()
    rd=json.loads(a.research.read_text()); row=rd["arms"][a.arm]
    assert digest(a.seed)==rd["archive_sha256"]==R23
    assert digest(a.new)==row["sha256"]
    npdelta=lambda words: batch_deltas(words,J)
    z=np.load(a.seed,allow_pickle=False); v=np.load(a.new,allow_pickle=False)
    initial=z["actual"]; words=v["actual"]
    np.testing.assert_array_equal(initial[:76],words[:76])
    np.testing.assert_array_equal(initial,load_angle_words(a.base/"submission.npz"))
    d=npdelta(initial)
    changes=[[] for _ in d]
    for move in row["moves"]:
        for j,s,t in apply(d,move,a.arm):
            changes[j].append((s,t))
    np.testing.assert_array_equal(d,npdelta(words))
    cs=read_circuit_family(a.base)
    layout=register_layout(cs)
    assert layout.batch_size==J and layout.brot==BITS
    a.out.mkdir(parents=True,exist_ok=False)
    receipts=[]
    for j,c in enumerate(cs):
        p=a.out/f"angle_k_{j}.kmb"
        new=wrap(c,changes[j][::-1]) if changes[j] else c
        assert c.num_qubits==new.num_qubits
        before=c.operation_statistics().num_toffoli_like
        after=new.operation_statistics().num_toffoli_like
        assert after==before
        new.to_file(p,format="kmb")
        receipts.append(dict(batch=j,T=after,Q=new.num_qubits,
                             CX_conjugation_pairs=len(changes[j]),sha256=digest(p)))
    np.savez_compressed(a.out/"submission.npz",angle_words=words)
    check(a.out,seed=52144)
    ss=score_card(v["w"].shape,BITS,J,sum(r["T"] for r in receipts),
                   max(r["Q"] for r in receipts),"row-changing exact output conjugation")
    assert ss["angle_T_pass"]==1226
    out=dict(archive_sha256=digest(a.new),seed_sha256=R23,
        E2_Ha=row["E2_Ha"],arm=a.arm,scope="exact isolated dirty FeMoCo lookup, not a full score",
        lookup_checks=81920,lookup_exact="PASS",batches=receipts,result=ss)
    (a.out/"receipt.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["result"],flush=True)

if __name__=="__main__":
    main()
