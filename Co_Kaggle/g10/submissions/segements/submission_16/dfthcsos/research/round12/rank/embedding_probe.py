"""Measure exact resource headroom of zero-LSB b6 embedding; no chemistry fit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from compact_lookup_frontier import score_card,bit_table
from prefix_dfs import build_cached_prefix
from rebase_lookup import quotient_rebase,int_words,wrap

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("archive",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
with np.load(a.archive,allow_pickle=False) as d:
    table=d["actual"]; edges=d["tree_edges"]; r,b,_=d["w"].shape
    assert int(d["bits"])==5
# Extra precision is not used. Check the two decodings give the same physical rotations.
np.testing.assert_array_equal(reconstruct_u_vectors(table/16,edges),
                              reconstruct_u_vectors((2*table)/32,edges))
rows=[]
for j in (6,7,8):
    counts=[]
    for z in batch_deltas(2*table,j):
        t,pairs,_=quotient_rebase(bit_table(z,6),6)
        c=wrap(build_cached_prefix(int_words(t,6),6,6,0,compress_output=True),pairs)
        counts.append((int(c.operation_statistics().num_toffoli_like),int(c.num_qubits)))
    T=sum(x[0] for x in counts);Q=max(x[1] for x in counts)
    if Q<=128:
        rows.append(score_card((r,b,12),6,j,T,Q,"embedded b5 into b6 with extra bit zero"))
a.out.write_text(json.dumps(dict(scope="resource-only C12 projection on identically decoded b5 words",
    source_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),rows=rows),indent=2)+"\n")
