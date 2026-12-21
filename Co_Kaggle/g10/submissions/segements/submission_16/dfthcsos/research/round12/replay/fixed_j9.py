"""Re-emit stock and quotient J9 FeMoCo lookups, and check the best requested archive."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import load_inputs,evaluate_words
from compact_lookup_frontier import score_card,bit_table
from prefix_dfs import build_cached_prefix
from rebase_lookup import quotient_rebase,int_words,wrap
from check_words import check

def run(path,out):
    with np.load(path,allow_pickle=False) as dat:
        u,w,actual,edges=(dat[k] for k in ("u","w","actual","tree_edges"))
        bits=int(dat["bits"])
    assert bits==5
    n=u.shape[-1]
    d=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),Hsym_lower=np.zeros(n*(n+1)//2)))
    m=evaluate_words(d,actual,edges,bits)
    out.mkdir()
    folder=out/"exact-quotient"; folder.mkdir()
    np.savez_compressed(folder/"submission.npz",angle_words=actual)
    sets=[[],[]]
    for slot,delta in enumerate(batch_deltas(actual,9)):
        raw=build_cached_prefix(delta,bits,6,0,compress_output=True)
        words,pairs,rank=quotient_rebase(bit_table(delta,bits),6)
        orb=wrap(build_cached_prefix(int_words(words,bits),bits,6,0,compress_output=True),pairs)
        for group,circ in zip(sets,(raw,orb)):
            group.append([int(circ.operation_statistics().num_toffoli_like),int(circ.num_qubits)])
        orb.to_file(folder/f"angle_k_{slot}.kmb",format="kmb")
    res=[score_card(w.shape,bits,9,sum(x[0] for x in group),max(x[1] for x in group),kind)
         for kind,group in zip(("J9 stock","J9 quotient"),sets)]
    check(folder,seed=61742)
    d=dict(scope="fixed FeMoCo diagnostic, not full score",archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
           chemistry_E2_ha=m["error_2"],resources=res,per_batch=sets,lookup_semantics="PASS")
    (out/"receipt.json").write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps(d),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    run(a.archive,a.out)
