"""Verify b5/b6 decoder parity and profile exact resource tradeoffs for C11/C12."""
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
np.testing.assert_equal(reconstruct_u_vectors(table/16,edges),
                        reconstruct_u_vectors((2*table)/32,edges))
rows=[]
for bits,js in ((5,(7,8,9)),(6,(6,7,8))):
    encoded=table<<(bits-5)
    for j in js:
        counts=[]
        for z in batch_deltas(encoded,j):
            t,pairs,_=quotient_rebase(bit_table(z,bits),6)
            c=wrap(build_cached_prefix(int_words(t,bits),bits,6,0,compress_output=True),pairs)
            counts.append((int(c.operation_statistics().num_toffoli_like),int(c.num_qubits)))
        T=sum(x[0] for x in counts);Q=max(x[1] for x in counts)
        if Q<=128:
            for C in (11,12):
                x=score_card((r,b,C),bits,j,T,Q,"exact emitted fixed word table; factor C projected")
                rows.append(dict(C=C,bits=bits,rank_ceiling=r*C,forward_headroom_at_lambda52=x["cap_at_lambda52"]-T,**x))
a.out.write_text(json.dumps(dict(scope="fixed FeMoCo resource only; no sixth-bit fit or full score",
    source_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),rows=rows),indent=2)+"\n")
