"""Measure unsupported matrix entries for an exact sparse FeMoCo atlas."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target

def diagnose(t, f):
    # Include any numerically nonzero coordinate, even inactive chatter.
    support=np.any(f!=0.0,axis=1)
    seen=support.any(axis=0)
    covered=(support.astype(np.int16).T@support.astype(np.int16))>0
    union=seen[:,None]&seen[None,:]
    return dict(union_floor_ha=float(np.linalg.norm(t[~union])),
                between_groups_additional_norm_ha=float(np.linalg.norm(t[union&~covered])),
                supported_group_floor_ha=float(np.linalg.norm(t[~covered])),
                union_numerical_columns=int(seen.sum()),covered_ordered_pairs=int(covered.sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('out',type=Path)
    p.add_argument('archives',type=Path,nargs='+')
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    out={}
    for path in a.archives:
        with np.load(path,allow_pickle=False) as d:
            r,b,c=d['w'].shape
            u=reconstruct_u_vectors(d['actual'][pair.n:]/(1<<(int(d['bits'])-1)),edges)
        f=pair.feature(u).reshape(r,b,-1)
        out[f'r{r}b{b}c{c}']=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**diagnose(t,f))
    a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
