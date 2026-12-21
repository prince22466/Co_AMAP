"""Dropped-entry E2 lower bound for tested FeMoCo orbital support masks."""
import argparse
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target
from structured_support import choose

def solve(t,pair,edges,u,w):
    weights=np.einsum("rbj,rb->rj",u*u,np.square(w).sum(axis=2))
    ans=[]
    for size in (72,68,64,56,48,40,32,24):
        rng=np.random.default_rng(7446)
        schemes={
            "local_importance":np.array([choose(p,edges,size) for p in weights]),
            "common_importance":np.repeat(choose(weights.sum(axis=0),edges,size)[None,:],len(u),axis=0),
            "local_random_seed7446":np.array([choose(p,edges,size) for p in rng.random(weights.shape)]),
        }
        for name,support in schemes.items():
            features=(support[:,pair.i]&support[:,pair.j]).astype(np.float64)
            seen=features.T@features>0
            e2=float(np.linalg.norm(t[~seen]))
            ans.append(dict(vertex_count=size,rule=name,E2_lower_bound_ha=e2,
                            omitted_fraction=float(np.mean(~seen))))
    return ans

def single_drop(t,pair):
    sq=np.square(t)
    rows=[]
    for k in range(pair.n):
        touched=(pair.i==k)|(pair.j==k)
        floor=(2*sq[touched].sum()-sq[np.ix_(touched,touched)].sum())**.5
        rows.append(dict(orbital=k,single_drop_floor_ha=float(floor)))
    return sorted(rows,key=lambda a:a["single_drop_floor_ha"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--seed",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--single-out",type=Path)
    q=p.parse_args()
    t,pair,edges=read_target(q.source)
    with np.load(q.seed,allow_pickle=False) as dat:
        r=solve(t,pair,edges,dat["u"],dat["w"])
    q.out.write_text(json.dumps({"scope":__doc__,"results":r},indent=2)+"\n")
    if q.single_out is not None:
        q.single_out.write_text(json.dumps({"scope": "Fixed shifted FeMoCo, with one orbital globally absent.",
            "rows": single_drop(t,pair)},indent=2)+"\n")
    for x in r: print(json.dumps(x),flush=True)
