"""Second-level FeMoCo window tree screen. See window_screen.py."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from window_screen import rank

def mixed_rank(window_a,window_b):
    o=window_a[0]^window_b[0]
    return rank(a^b^o for a,b in zip(window_a,window_b))

def mst_cost(blocks):
    # Complete windows only.
    groups=list(range(len(blocks)))
    def rep(i):
        while groups[i]!=i:
            groups[i]=groups[groups[i]]
            i=groups[i]
        return i
    cost=0
    for v,a,b in sorted((mixed_rank(blocks[a],blocks[b]),a,b)
                        for a,b in combinations(range(len(blocks)),2)):
        i,j=rep(a),rep(b)
        if i!=j:
            groups[i]=j
            cost+=v
    return cost

def nested(w,k):
    L=1<<k
    outer=[w[i:i+L] for i in range(0,len(w),L)]
    full=outer[:-1]
    assert 0<len(outer[-1])<L
    last=outer[-1]
    main=mst_cost(full)
    plans=[]
    for parent,p in enumerate(full):
        edge=mixed_rank(p,last)
        centered=[[x^v[0] for x in v] for v in outer]
        n=len(last)
        centered[-1].extend(centered[parent][n:])
        # Free linear equivalence: if all required low predicate bits and
        # low root output are available, every complete window can be
        # recovered by adding its path terms. Conversely the edge-selector
        # basis and low root spans lie in these windows' column span, so
        # common output rebasing does not change the mixed ranks below.
        low=[sum(v[x]<<(35*h) for h,v in enumerate(centered)) for x in range(L)]
        # Assert our chosen extension yields all actual table words exactly.
        assert all(((low[x]>>(35*h))&((1<<35)-1))^b[0]==b[x]
                   for h,b in enumerate(outer) for x in range(len(b)))
        for j in range(1,k):
            Z=1<<j
            b=[low[i:i+Z] for i in range(0,L,Z)]
            ec=mst_cost(b)
            nl=(1<<j)-1-j
            nh=(1<<(k-j))-1-(k-j)
            plans.append(dict(outer_low_bits=k,partial_parent=parent,inner_low_bits=j,
                              outer_mixed=main+edge,inner_mixed=ec,inner_full_low_high=nl+nh,
                              single_build_total=main+edge+ec+nl+nh,
                              inner_full_bank_scratch_only=nl+nh+3))
    return min(plans,key=lambda row:row["single_build_total"])

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--candidate",required=True,type=Path)
    p=a.parse_args()
    with np.load(p.candidate/"submission.npz",allow_pickle=False) as z:
        ds=batch_deltas(z["angle_words"],5)
    results=[]
    for d in ds:
        assert d.shape==(1219,5) and np.all(d<128)
        w=[int(x) for x in sum(d[:,j].astype(np.uint64)<<(7*j) for j in range(5))]
        results.append({k:nested(w,k) for k in (9,10)})
    print(json.dumps(dict(lanes=results,outer_width_totals={k:sum(l[k]["single_build_total"] for l in results) for k in (9,10)},
                          lane_specific_best=sum(min(v["single_build_total"] for v in l.values()) for l in results)),
                     indent=2))
if __name__=="__main__":
    main()

