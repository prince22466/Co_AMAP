"""Rebind a verifier-checked packed FeMoCo target to a different word table."""
import argparse
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from merge_probe import N, feature

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("source",type=Path)
parser.add_argument("setup",type=Path)
parser.add_argument("output",type=Path)
parser.add_argument("--bits",type=int,default=12)
p=parser.parse_args()
a=np.load(p.source,allow_pickle=False)
d=np.load(p.setup,allow_pickle=False)
u=reconstruct_u_vectors(a["angle_words"]/2**(p.bits-1),a["tree_edges"])
r,b,c=a["W"].shape
f=feature(u[N:]).reshape(r,b,-1)
np.savez(p.output,u=u,f=f,w=a['W'].astype(np.float64),wb=a['H2_I'].astype(np.float64),
         **{k:d[k] for k in ("i","j","norm","m","one","S","beta","ecore")})
