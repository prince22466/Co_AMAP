"""Repack the chemistry-equivalent J8 completed table into an R14 diagnostic."""
import argparse
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dead_branch_completion import dead_mask

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original_diagnostic",type=Path)
    p.add_argument("completed_lookup_archive",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    with np.load(args.original_diagnostic,allow_pickle=False) as original:d=dict(original)
    with np.load(args.completed_lookup_archive,allow_pickle=False) as completed:a=completed["angle_words"]
    bits=int(d["bits"]); mask=int(d["mask"]); n=d["u"].shape[-1]
    assert bits==6 and a.shape==d["actual"].shape
    np.testing.assert_array_equal(a&15,d["actual"]&15)
    assert np.all((a==d["actual"])|dead_mask(d["actual"],d["tree_edges"],bits))
    np.testing.assert_allclose(reconstruct_u_vectors(a/32,d["tree_edges"])[n:],d["u"].reshape(-1,n),rtol=0.,atol=5e-14)
    d.update(actual=a,words=a[n:].reshape(d["words"].shape),templates=a&mask)
    np.savez_compressed(args.out,**d)
