"""Compose verified FeMoCo lookup batches at one common J from tested layouts."""
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.circuits import read_circuit_family, register_layout
from dfthcsos.example_submission.angle_k_reference_circuit import load_angle_words
from compact_lookup_frontier import score_card
from check_words import check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("layouts",type=Path,nargs="+")
    a=p.parse_args()
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    pin=digest(a.archive)
    with np.load(a.archive,allow_pickle=False) as d: words,b,shape=d["actual"],int(d["bits"]),d["w"].shape
    cards=[json.loads((l/"receipt.json").read_text()) for l in a.layouts]
    j=cards[0]["J"]
    for l,c in zip(a.layouts,cards,strict=True):
        assert c["input_sha256"]==pin and c["lookup_exact"]=="PASS" and c["J"]==j
        np.testing.assert_array_equal(load_angle_words(l/"submission.npz"),words)
    selected=[]
    a.out.mkdir()
    shutil.copyfile(a.layouts[0]/"submission.npz",a.out/"submission.npz")
    for i, rs in enumerate(zip(*(c["batches"] for c in cards),strict=True)):
        k=min(range(len(rs)),key=lambda k:(rs[k]["new_T"],rs[k]["Q"],k))
        file=f"angle_k_{i}.kmb"
        src=a.layouts[k]/file
        shutil.copyfile(src,a.out/file)
        selected.append(dict(batch=i,layout_index=k,T=rs[k]["new_T"],Q=rs[k]["Q"],sha256=digest(src)))
    circuits=read_circuit_family(a.out)
    layout=register_layout(circuits)
    assert layout.batch_size==j
    t=sum(c.operation_statistics().num_toffoli_like for c in circuits)
    q=max(c.num_qubits for c in circuits)
    assert t==sum(x["T"] for x in selected) and q==max(x["Q"] for x in selected)<=128
    check(a.out,seed=52144)
    out=dict(archive_sha256=pin,source_receipt_sha256=[digest(l/"receipt.json") for l in a.layouts],
             layout_names=[l.name for l in a.layouts],selected=selected,
             result=score_card(shape,b,j,t,q,"iterated layout per batch"),E2_Ha=cards[0]["E2_Ha"],
             lookup_exact="PASS")
    (a.out/"receipt.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["result"],flush=True)

if __name__=="__main__":
    main()
