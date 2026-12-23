"""Alternative initialization from the supplied FeMoCo chemistry: no circuits copied."""
import argparse
from pathlib import Path
import sys
import numpy as np


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--research',required=True,type=Path)
    a.add_argument('--input',required=True,type=Path)
    a.add_argument('--output',required=True,type=Path)
    opt=a.parse_args()
    sys.path.insert(0,str((opt.research/'round04').resolve()))
    from compact_partition import partition
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    with np.load(opt.input,allow_pickle=False) as dat:
        u=reconstruct_u_vectors(dat['angle_words']/64.,dat['tree_edges'])[76:].reshape(9,127,76)
        w=dat['W']
    rng=np.random.default_rng(20261222)
    chosen=[]
    for group in range(9):
        gram=(w[group]@w[group].T)**2
        np.fill_diagonal(gram,0.)
        ranked=np.argsort(-gram.sum(1),kind='stable')[:122]
        for part in partition(gram,ranked[4:],59,2,rng):
            chosen.append(u[group,np.r_[ranked[:4],part]])
    np.save(opt.output,np.stack(chosen))


if __name__=='__main__': main()
