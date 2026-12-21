"""Emit and exhaustively verify exact lookup semantics (not submission scoring)."""
import argparse,json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from prefix_dfs import build_cached_prefix
from check_words import check
from window_templates import case,project,J,L

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--out",required=True,type=Path)
p.add_argument("paths",type=Path,nargs="+")
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
for path in a.paths:
    shape,bits,_,g,_,_=case(path)
    k=2 if bits==5 else 1
    w=project(g,bits,range(bits-1),k)[k]
    folder=a.out/f"b{bits}-k{k}"
    folder.mkdir()
    with (folder/"submission.npz").open("xb") as f:
        np.savez_compressed(f,angle_words=w)
    qs,ts=[],[]
    for slot,d in enumerate(batch_deltas(w,J)):
        c=build_cached_prefix(d,bits,L,0,compress_output=True)
        qs.append(c.num_qubits);ts.append(c.operation_statistics().num_toffoli_like)
        c.to_file(folder/f"angle_k_{slot}.kmb",format="kmb")
    expect={5:1202,6:1125}
    assert sum(ts)==expect[bits]
    check(folder,seed=90347)
    print(json.dumps({"bits":bits,"k":k,"gates":sum(ts),"max_qubits":max(qs),"semantic_check":"PASS"}),flush=True)
