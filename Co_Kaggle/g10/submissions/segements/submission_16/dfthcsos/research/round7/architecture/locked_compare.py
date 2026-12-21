"""Preserve, rather than regauge, the actual Round 7 co-fit words."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from compact_lookup_frontier import score_card
from prefix_dfs import build_cached_prefix
from shannon_lookup import build


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with np.load(a.case,allow_pickle=False) as d:
        table=d["actual"]
        bits=int(d["bits"])
        shape=d["w"].shape
    results=[]
    for method in ("ANF DFS","Shannon"):
        t=q=0
        for batch in batch_deltas(table,7):
            c=(build(batch,bits,2,6) if method=="Shannon" else
               build_cached_prefix(batch,bits,6,0,compress_output=True))
            t+=c.operation_statistics().num_toffoli_like
            q=max(q,c.num_qubits)
        results.append(score_card(shape,bits,7,t,q,method,actual_locked=True))
    a.out.write_text(json.dumps({"input_sha256":hashlib.sha256(a.case.read_bytes()).hexdigest(),
                                "results":results},indent=2)+"\n")

if __name__=="__main__":
    main()
