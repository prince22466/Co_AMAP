"""Conjugate the isolated fixed FeMoCo lookup by exact address CNOTs."""
import argparse, io, json
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.scoreinfra.circuits import read_circuit_family,register_layout
from dfthcsos.example_submission.angle_k_reference_circuit import load_angle_words
from compact_lookup_frontier import score_card
from check_words import check
from address_regroup import A,N,WIDTH,BITS,J,pairs,perm_map,digest

def wrap_address(circuit, masks):
    sele=[str(x) for x in register_layout([circuit]).selection]
    assert len(sele)==WIDTH
    pre=[f"CX {sele[i]} {sele[j]}" for i,j in pairs(masks)]
    buf=io.StringIO();circuit.to_file(buf,format="kmx")
    lines=buf.getvalue().splitlines()
    pos=max((i for i,x in enumerate(lines) if x.startswith("REGISTER ")),default=-1)+1
    return km.Circuit("\n".join(lines[:pos]+pre+lines[pos:]+pre[::-1])+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=Path);p.add_argument("base",type=Path)
    p.add_argument("candidate",type=Path);p.add_argument("research",type=Path)
    p.add_argument("out",type=Path)
    x=p.parse_args()
    rd=json.loads(x.research.read_text())
    row=next(z for r in rd["results"].values() for z in r["finalist"] if z["output"]==x.candidate.stem)
    assert digest(x.seed)==rd["seed_sha256"] and digest(x.candidate)==row["archive_sha256"]
    s=np.load(x.seed,allow_pickle=False); d=np.load(x.candidate,allow_pickle=False)
    initial=s["actual"]; candidate=d["actual"]
    np.testing.assert_array_equal(initial,load_angle_words(x.base/"submission.npz"))
    np.testing.assert_array_equal(candidate,initial[perm_map(row["masks"])[:A]])
    cs=read_circuit_family(x.base); l=register_layout(cs)
    assert l.batch_size==J and l.brot==BITS and len(l.selection)==WIDTH
    x.out.mkdir(parents=True,exist_ok=False)
    recs=[]
    for i,c in enumerate(cs):
        p=x.out/f"angle_k_{i}.kmb"; w=wrap_address(c,row["masks"])
        old=c.operation_statistics().num_toffoli_like;new=w.operation_statistics().num_toffoli_like
        assert old==new and c.num_qubits==w.num_qubits
        w.to_file(p,format="kmb")
        recs.append(dict(batch=i,old_T=old,new_T=new,Q=w.num_qubits,sha256=digest(p),
                         CX_wrappers=2*len(pairs(row["masks"]))))
    np.savez_compressed(x.out/"submission.npz",angle_words=candidate)
    check(x.out,seed=52144)
    sc=score_card(d["w"].shape,BITS,J,sum(r["new_T"] for r in recs),max(r["Q"] for r in recs),
                  "Exact FeMoCo address regrouping")
    out=dict(archive_sha256=digest(x.candidate),seed_sha256=digest(x.seed),scope="isolate exact lookup; no complete score",
        E2_Ha=row["final_word_E2_Ha"],masks=row["masks"],layout=sc,checks=81920,lookup_exact="PASS",batches=recs)
    (x.out/"receipt.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["layout"],flush=True)

if __name__=="__main__":
    main()
