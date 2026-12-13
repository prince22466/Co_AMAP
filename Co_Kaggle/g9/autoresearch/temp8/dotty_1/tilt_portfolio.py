"""Experimental target triage: frame leverage versus necessary tilt burden.

From g9: python -m autoresearch.temp8.dotty_1.tilt_portfolio \
  submissions/submission_13.csv autoresearch/temp8/dotty_1/frontier_numeric.json \
  tilt_portfolio_receipt.json
Every candidate is hypothetical. Lower leverage and larger angle burden are
not proof that one target is easier than another. Use the maximum of
the line-slice count and the lattice-point count: for a generic shift with
exactly floor(L) lines in each direction, every axis-aligned unit tile
contains a distinct interior lattice point.
"""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds,grid_side,groups,side
from .frontier_budget import lift
from .portfolio_spread import BASE,GOAL,PIN,FRONTIER_NUMERIC
from .ultra_transfer.line_budget import threshold

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path);parser.add_argument("frontier",type=Path)
    parser.add_argument("receipt",type=Path)
    p=parser.parse_args()
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest(p.baseline)==PIN and digest(p.frontier)==FRONTIER_NUMERIC
    snapshot=json.loads(p.frontier.read_bytes())
    b={n:grid_side(n) for n in range(1,1001)}
    seen=set()
    lattice_slack=[]
    for n,r in groups(p.baseline):
        seen.add(n)
        rr=np.asarray(r,float)
        L=side(bounds(rr))
        b[n]=min(b[n],L)
        axis_count=int(np.sum(abs((rr[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)<1e-12))
        lattice_slack.append(math.floor(L+1e-10)**2-axis_count)
    assert min(lattice_slack)>=0
    excluded={75,115,138,190,219,250,283,317,318}
    bank=[]
    for n,upper,lower in snapshot["numeric_bounds"]:
        k=grid_side(n)
        if n in seen or k*k-n<=5 or float(upper)<k-1e-7: continue
        for shrink in (.006,.008,.01,.015,.02):
            L=k-shrink
            if L<=max(float(lower),math.sqrt(n))+1e-7: continue
            t=threshold(n,L)["spacing_limit_screen"]
            if t["min_nonaxis"] is None or t["mean_folded_deg"] is None: continue
            vector=np.zeros(1001)
            for m,g in lift(b,n,L).items(): vector[m]=g
            gain=float(vector.sum())
            if gain < .001: continue
            bank.append((dict(n=n,k=k,L=L,lower=float(lower),mean_deg=t["mean_folded_deg"],
                                  min_nonaxis=max(t["min_nonaxis"],n-math.floor(L)**2),total_gain=gain,
                                  affected=int(np.count_nonzero(vector))),vector))
    found={}
    for mode in ("all","exclude_current_lanes"):
        entries=[r for r in bank if mode=="all" or r[0]["n"] not in excluded]
        X=np.array([v for _,v in entries])
        rows=[r for r,_ in entries]
        # At most 24 candidates, assembled by three unlike figures of merit.
        ids=set()
        for key in (lambda j:-rows[j]["total_gain"],
                    lambda j:-(rows[j]["total_gain"]/max(1,rows[j]["min_nonaxis"])),
                    lambda j:-(rows[j]["total_gain"]/max(1,rows[j]["mean_deg"]))):
            visited=set()
            for j in sorted(range(len(rows)),key=key):
                n=rows[j]["n"]
                if n in visited: continue
                ids.add(j);visited.add(n)
                if len(visited)==8:break
        best=[None,None]
        for comb in combinations(sorted(ids),4):
            seed=[rows[i] for i in comb]
            if len({r["k"] for r in seed})!=4: continue
            V=X[list(comb)]
            gains=V.max(axis=0)
            gain=float(gains.sum())
            worst=float(min(np.delete(V,j,axis=0).max(axis=0).sum() for j in range(4)))
            max_gain=float(gains.max())
            cost=sum(r["min_nonaxis"] for r in seed)
            for i,loss in enumerate((max_gain,gain-worst)):
                if gain-loss<=BASE-GOAL: continue
                rank=(cost,sum(r["n"] for r in seed),-(gain-loss))
                if best[i] is None or rank<best[i][0]:
                    best[i]=(rank,dict(seeds=seed,projected=BASE-gain,
                       one_size_removed=BASE-gain+max_gain,one_family_removed=BASE-worst,
                       sum_necessary_nonaxis=cost))
        found[mode]={"single_size_reversion":best[0][1] if best[0] else None,
                     "single_family_reversion":best[1][1] if best[1] else None,
                     "shortlist":len(ids),"population":len(entries)}
    result=dict(baseline_sha256=PIN,frontier_numeric_sha256=FRONTIER_NUMERIC,
      archive_lattice_checks=len(lattice_slack),archive_min_lattice_slack=min(lattice_slack),
      result="planning only; no verified packing or score",results=found)
    p.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
