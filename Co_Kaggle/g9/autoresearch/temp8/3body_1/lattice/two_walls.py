"""Simultaneously repack opposite walls with independently angled strips."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from mobile import selection
from sliding import sliding_lattice
from walls import patch

def trial(item):
    side,phi,rowphase,edge,slack=item
    base=sliding_lattice(side,phi,rowphase,edge)
    templates=list(product((0.,-.16,.16,np.pi/4),(1.2,2.2,3.2),((.0,.0),(.5,.5))))
    patches=[[(k,patch(side,k[1],k[0],k[2],wall)) for k in templates] for wall in (0,2)]
    best=(len(base),0)
    q=base
    tag=None
    samples=0
    for (a,l),(b,r) in product(*patches):
        if not len(l) or not len(r):
            continue
        # The two disjoint wall bands cannot have an internal cross overlap.
        assert a[1]+b[1]<side
        x,k=selection(base,np.r_[l,r],slack)
        score=(len(x),min(k,len(x)-k))
        samples+=1
        if score>best:
            best=score
            q=x
            tag=[a,b]
    return dict(side=side,angle=phi,row_phase=rowphase,edge=edge,slack=slack,base=len(base),
                tests=samples,count=best[0],minority_count=best[1],patches=tag),q

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    p=parser.parse_args()
    p.out.mkdir()
    specs=list(product((15.9997,17.9847),(.118,.126,.133),(.0625,.5),(.0,.5,1.),(0.,.03)))
    with ProcessPoolExecutor(5) as pool, (p.out/"trials.jsonl").open("w") as stream:
        for i,(r,q) in enumerate(pool.map(trial,specs)):
            if r["count"]>=(242 if r["side"]<16 else 308):
                name=f"seed_{i:03}.npy"
                np.save(p.out/name,q)
                r["seed"]=name
            print(json.dumps(r),file=stream,flush=True)

if __name__=="__main__":
    main()
