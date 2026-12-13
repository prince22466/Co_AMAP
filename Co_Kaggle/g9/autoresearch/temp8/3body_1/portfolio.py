"""Audit where the score can move. Reported sides are targets, not offers."""
import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

def read(path):
    out = defaultdict(list)
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["n"])].append(tuple(float(r[k]) for k in ("x", "y", "angle")))
    return out

def side(rows):
    x,y,a=np.asarray(rows).T
    h=(np.abs(np.cos(a))+np.abs(np.sin(a)))*.5
    return max((x+h).max()-(x-h).min(), (y+h).max()-(y-h).min())

def main():
    grid={n:1+math.isqrt(n-1) for n in range(1,1001)}
    base=grid.copy()
    baseline=read(Path("s13.csv"))
    for n, rows in baseline.items():
        assert len(rows)==n
        base[n]=min(grid[n],side(rows))
    total=sum(base[n]/math.sqrt(n)-1 for n in base)
    target=total-22.04
    print("screen_baseline",total,"gap",target)
    omitted=grid.keys()-baseline.keys()
    nonsquare=[n for n in omitted if grid[n]**2!=n]
    print("omitted",len(omitted),"perfect squares",len(omitted)-len(nonsquare),"non-square",len(nonsquare),"non-square grid contribution",sum(grid[n]/math.sqrt(n)-1 for n in nonsquare))
    print("omitted closest to (k-1)^2", sorted((n-(grid[n]-1)**2,n) for n in nonsquare)[:32])
    wins={}
    for name in ('s1','s2','s3','s4','s5','s6','t6','t7'):
        rows_by_n=read(Path(name+'.csv'))
        per_archive=[]
        for n,rows in rows_by_n.items():
            if len(rows)!=n: continue
            gain=(base[n]-side(rows))/math.sqrt(n)
            if gain > 1e-8:
                per_archive.append((gain,n))
                if gain > wins.get(n,(0,None))[0]:
                    wins[n]=(gain,name)
        print(name,len(rows_by_n),len(per_archive),sorted(per_archive,reverse=True)[:6])
    print("unique archive wins",len(wins),"aggregate",sum(g for g,_ in wins.values()))
    with open("gaps.csv",newline="") as f:
        recs={int(r["n"]):float(r["reported_frontier_side"]) for r in csv.DictReader(f)}
    rank=sorted(((base[n]-s)/math.sqrt(n),n,s) for n,s in recs.items() if s < base[n]-1e-8)[::-1]
    om=[r for r in rank if r[1] in omitted]
    print("record targets",len(rank),sum(g for g,_,_ in rank),"omitted with lower record",len(om),sum(g for g,_,_ in om),"top omitted",om[:10])
    accum=0.0
    for i,(g,n,s) in enumerate(rank,1):
        accum+=g
        if accum>target:
            print("as_if_exact_targets",i,"headroom",accum-target)
            break
    print("top rank",rank[:24])
    print("bucket: band, count, sum, top")
    for lo,hi in [(1,100),(101,250),(251,500),(501,750),(751,1000)]:
        b=[r for r in rank if lo<=r[1]<=hi]
        print(lo,hi,len(b),sum(r[0] for r in b),b[:3])
if __name__=="__main__":
    main()
