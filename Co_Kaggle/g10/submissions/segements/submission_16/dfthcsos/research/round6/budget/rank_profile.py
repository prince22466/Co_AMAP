"""Explain the measured J7/L6 rank plateau on exact diagnostic words."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from banked_anf import anf_coefficients, output_basis, rank_terms
from compact_qrom import bit_table
from compact_lookup_frontier import case,score_card,dfs_dims,configure


def measure(path):
    j,l,k=7,6,0
    shape,bits,w,g,err,metrics=case(path)
    n=(len(g)-1).bit_length()
    if n!=10:
        raise ValueError("This diagnostic is for the moderate ten-address-bit FeMoCo controls.")
    hist=collections.Counter()
    q,over=dfs_dims(n,bits*j,l,k)
    for batch in batch_deltas(g,j):
        f=anf_coefficients(output_basis(bit_table(batch,bits))[0]).reshape(16,64,-1)
        for out in range(f.shape[-1]):
            mix=f[1:,1:,out]
            hist[sum(1 for _ in rank_terms(mix))]+=1
    fixed=over*len(batch_deltas(g,j))
    mixed=sum(n*((r+1)//2) for r,n in hist.items())
    live=sum(n for rank,n in hist.items() if rank)
    cap=1250
    return dict(shape=list(shape),bits=bits,E2_ha=metrics["error_2"],word_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                rank_histogram=dict(sorted(hist.items())),live_outputs=live,cache_t=fixed,mixed_t=mixed,
                current_mixed_t_per_live_output=mixed/live,
                max_average_mixed_t_per_currently_live_output_at_1250=(cap-fixed)/live,
                missing_mixed_t_at_1250=max(0,fixed+mixed-cap),
                **score_card(shape,bits,j,fixed+mixed,q,"profile",low_split=l,prefix_bits=k))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--g10",type=Path,required=True)
    p.add_argument("--cases",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    configure(a.g10)
    r=[measure(c) for c in a.cases]
    a.out.write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r))
