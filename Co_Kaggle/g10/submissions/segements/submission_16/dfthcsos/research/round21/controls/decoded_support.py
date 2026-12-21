"""Early chemistry rejection on exact support of FeMoCo Givens-tree words."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def exact_support(words, edges, bits):
    visited = {0}
    live = np.zeros((len(words), len(edges)+1), dtype=bool)
    live[:,0] = True
    quarter = 1 << (bits-2)
    for i, (p,c) in enumerate(edges):
        if p not in visited or c in visited:
            raise ValueError("not a parent-before-child tree")
        residue = words[:,i] % (2*quarter)
        parent_live = live[:,p].copy()
        live[:,p] = parent_live & (residue != quarter)
        live[:,c] = parent_live & (residue != 0)
        visited.add(c)
    return live


def floors(t, i, j, orbital_support):
    # A matrix entry survives only if its two feature labels occur somewhere
    # inside the same group. Coefficients/signs/rank otherwise unconstrained.
    rows = orbital_support[...,i] & orbital_support[...,j]
    per_group = np.any(rows,axis=1)
    actual = np.zeros(t.shape,dtype=bool)
    for a in per_group:
        actual |= a[:,None] & a[None,:]
    wide = np.any(per_group,axis=0)
    shared = wide[:,None] & wide[None,:]
    norm=lambda m:float(np.linalg.norm(t[~m]))
    hist=lambda ar:{str(k):int(v) for k,v in zip(*np.unique(ar,return_counts=True))}
    return dict(group_count=len(per_group), row_size_histogram=hist(orbital_support.sum(axis=-1)),
                group_pair_labels=per_group.sum(axis=1).tolist(),
                group_coordinates_union=int(actual.sum()), pooled_coordinates_union=int(shared.sum()),
                group_exact_support_floor_Ha=norm(actual), pooled_exact_support_floor_Ha=norm(shared),
                max_included_target_Ha=float(np.linalg.norm(t[actual])),
                gate_Ha=.02, rejects=bool(norm(actual)>.02))


def main():
    from quantized_pursuit import read_target
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("inputs",nargs="+",type=Path)
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    receipt={"source_sha256":sha(a.s14),"cases":[]}
    for path in a.inputs:
        with np.load(path,allow_pickle=False) as z:
            r,b,c=z["w"].shape
            bits=int(z["bits"])
            words=z["actual"][pair.n:]
            np.testing.assert_array_equal(edges,z["tree_edges"])
            f=exact_support(words,edges,bits)
            u=reconstruct_u_vectors(words/(1<<(bits-1)),edges)
            # Symbolic zeros correspond to exact trig zeros; float64 sin/cos
            # can leave at most rounding leakage. Do not mark live coordinates
            # dead based on amplitude.
            leakage=float(np.max(np.abs(u[~f]),initial=0))
            assert leakage<1.e-13
            row=floors(t,pair.i,pair.j,f.reshape(r,b,-1))
            row.update(shape=[r,b,c],bits=bits,archive=path.parent.name,sha256=sha(path),
                       max_float64_value_at_symbolic_zero=leakage)
        receipt["cases"].append(row)
        print(row,flush=True)
    a.out.write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    main()
