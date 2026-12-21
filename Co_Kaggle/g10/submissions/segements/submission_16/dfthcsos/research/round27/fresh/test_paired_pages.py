"""Known-answer 12-bit address, partial upper page, dirty words/undo checks."""
import tempfile
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from paired_pages import build
from check_words import check
import sys

def main():
    rng=np.random.default_rng(42)
    for size,js in ((2077,5),(2140,4),(2311,4),(1137,4)):
        w=rng.integers(0,128,size=(size,2*js-1),dtype=np.int64)
        # One deliberately zero upper slot and uncorrelated dirty target words.
        w[size//2]=0
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            np.savez_compressed(out/"submission.npz",angle_words=w)
            for i,delta in enumerate(batch_deltas(w,js)):
                c=build(delta,7,6,1)
                c.to_file(out/f"angle_k_{i}.kmb",format="kmb")
            check(out,seed=52144)
if __name__=="__main__":
    main()
