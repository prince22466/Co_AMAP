"""Plan diversified frame seed sets under one lost target, never create offers."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from autoresearch.common.geometry import bounds,grid_side,groups,side
from .frontier_budget import Table,lift

PIN="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
FRONTIER="ff686b445a8003a85b8cb3c5d65001b27cbb3fa27c8fef1a375e2c0579589f31"
FRONTIER_NUMERIC="999a67e066df5afea2d241e475a8a52458445e9f33bdbe7cefff481128d3b449"
BASE=22.077132078057012
GOAL=22.04

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("frontier",type=Path)
    p=parser.parse_args()
    sha=hashlib.sha256(p.baseline.read_bytes()).hexdigest()
    fsha=hashlib.sha256(p.frontier.read_bytes()).hexdigest()
    if sha!=PIN or fsha not in (FRONTIER,FRONTIER_NUMERIC):
        raise ValueError((sha,fsha))
    if fsha==FRONTIER:
        table=Table()
        table.feed(p.frontier.read_text())
        ub_lb={n:(r[5],r[7]) for n,r in table.rows.items()}
    else:
        snapshot=json.loads(p.frontier.read_bytes())
        assert snapshot["source_html_sha256"]==FRONTIER
        ub_lb={int(n):(u,l) for n,u,l in snapshot["numeric_bounds"]}
    b={n:grid_side(n) for n in range(1,1001)}
    incumbents=set()
    for n,r in groups(p.baseline):
        incumbents.add(n)
        b[n]=min(b[n],side(bounds([tuple(map(float,x)) for x in r])))
    allowed=[]
    for n in range(6,325):
        k=grid_side(n)
        if n in incumbents or k*k-n<=5:
            continue
        u,l=ub_lb[n]
        lo=max(float(l),math.sqrt(n))
        upper=float(u)
        if lo<b[n]-1e-7 and upper>=b[n]-1e-7:
            allowed.append((n,k,lo))
    ns=np.array([r[0] for r in allowed])
    shells=np.array([r[1] for r in allowed])
    low=np.array([r[2] for r in allowed])
    ids=np.arange(len(ns))
    by_delta={}
    for delta in (.006,.008,.010,.012):
        A=np.zeros((len(ns),1001))
        for i,n in enumerate(ns):
            if shells[i]-delta<=low[i]:
                continue
            for m,g in lift(b,int(n),float(shells[i]-delta)).items():
                A[i,m]=g
        sol={}
        for cool in (False,True):
            # Also show the best prospective pair/triple excluding the already tested
            # six-deficit solo targets instead of conflating repeated combinations.
            allow=ids[(~np.isin(ns,[250,283,318])) if cool else np.ones(len(ids),bool)]
            allow=allow[np.sum(A[allow],axis=1)>0]
            # Vectorized, exhaustive over viable row triples, but apply same-shell
            # filter to discourage relying on alternative seeds in one density shell.
            result=[]
            for size in (1,2,3):
                top=[]
                for prefix in combinations(allow,size-1):
                    if len({shells[i] for i in prefix})!=len(prefix):
                        continue
                    nxt=allow[(allow>prefix[-1])& ~np.isin(shells[allow],shells[list(prefix)])] if prefix else allow
                    if not len(nxt):
                        continue
                    lead=np.maximum.reduce(A[list(prefix)],axis=0) if prefix else np.zeros(1001)
                    full=np.maximum(lead,A[nxt])
                    totals=full.sum(axis=1)-full.max(axis=1)
                    idx=int(totals.argmax())
                    j=tuple([*prefix,int(nxt[idx])])
                    top.append((float(totals[idx]),j))
                if not top:
                    continue
                robust,idxs=max(top,key=lambda r:(r[0],tuple(-int(ns[i]) for i in r[1])))
                f=np.maximum.reduce(A[list(idxs)],axis=0)
                recovered=np.flatnonzero(f)
                def one_family_drop(skip):
                    survivors=[A[i] for i in idxs if i!=skip]
                    return BASE-float(np.maximum.reduce(survivors,axis=0).sum()) if survivors else BASE
                row=dict(seed_sizes=[int(ns[i]) for i in idxs],side_targets=[float(shells[i]-delta) for i in idxs],
                    certified_lower=[float(low[i]) for i in idxs],affected=len(recovered),
                    worst_case_n=int(f.argmax()),projected=BASE-float(f.sum()),
                    worst_single_target_drop=BASE-robust,qualifies_for_one_target_slack=BASE-robust<GOAL,
                    worst_whole_family_drop=max(one_family_drop(x) for x in idxs))
                assert BASE-robust>=row["projected"] and np.all(f>=0)
                result.append(row)
            sol["excluding_tested_solo_sizes" if cool else "all_viable_sizes"]=result
        by_delta[str(delta)]=sol
    print(json.dumps(dict(baseline_sha256=sha,frontier_sha256=FRONTIER,eligible_fallbacks=len(ns),
                          design_only=True,results=by_delta),indent=2))

if __name__=="__main__":
    main()
