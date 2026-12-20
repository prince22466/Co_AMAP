"""Prepare angle-only sensitivity fixtures from our own compact FeMoCo initializer.

Each child is a logical low-precision diagnostic, not a valid submission.
The optional shuffled arm keeps the histogram per angle but changes alignment.
"""
import argparse
from pathlib import Path
import numpy as np
from angle_screen import Problem,huffman,encode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bits",type=int,nargs="+",default=[8,10,12])
    p.add_argument("--shuffle",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    m=Problem(a.seed)
    e=huffman(m.u,np.sum(m.w**2,axis=-1).ravel())
    # One-body references physically recomputed at the seed's own numerical X.
    one=m.spectral_one(m.packed_x(m.u))
    u=np.concatenate((one,m.u))
    rng=np.random.default_rng(62534)
    for bits in a.bits:
        w=encode(u,e,bits,short=True)
        for tag in (("ordered","shuffled") if a.shuffle else ("ordered",)):
            child=w.copy()
            if tag=="shuffled":
                for j in range(child.shape[1]):
                    child[:,j]=rng.permutation(child[:,j])
            out=a.out/f"{tag}-{bits}.npz"
            np.savez_compressed(out,**(m.data|dict(angle_words=child,tree_edges=e)))
            print(out,child.shape,flush=True)


if __name__=="__main__":
    main()
