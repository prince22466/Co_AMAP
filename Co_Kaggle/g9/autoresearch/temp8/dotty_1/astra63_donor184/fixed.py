"""Fixed-host exact test using the disjoint radius-1/2 inscribed disks."""
import csv, json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

GATE=Fraction("13.9999")
D=Path(__file__).parent
def prove(path,entrant):
    rows=list(csv.DictReader(path.open()))
    p=[(Fraction(r["x"]),Fraction(r["y"])) for r in rows]
    scale=10**22
    assert all((v*scale).denominator==1 for e in p for v in e)
    q=[tuple(int(v*scale) for v in e) for e in p]
    kd=cKDTree(np.array(p,dtype=float))
    lo=int(entrant*scale/2); hi=int((GATE-entrant/2)*scale); radius=int((1+entrant)*scale/2)
    assert Fraction(lo,scale)==entrant/2 and Fraction(hi,scale)==GATE-entrant/2
    assert len(p)==183
    stack=[(lo,lo,hi,hi,0)]; closed=0; unresolved=0
    while stack:
        x,y,u,v,depth=stack.pop()
        _,i=kd.query([(x+u)/(2*scale),(y+v)/(2*scale)])
        X,Y=q[i]
        # KD tree merely chooses an index; test every corner exactly.
        if max(abs(X-x),abs(X-u))**2+max(abs(Y-y),abs(Y-v))**2 < radius**2:
            closed+=1
            continue
        if depth==15:
            unresolved+=1
            break
            continue
        z=(x+u)//2;t=(y+v)//2
        stack.extend((a,b,c,d,depth+1) for a,b,c,d in ((x,y,z,t),(z,y,u,t),(x,t,z,v),(z,t,u,v)))
    return dict(closed=closed,unresolved=unresolved)
out={}
for path in sorted((D/"weighted").glob("*/*.csv")):
    out[str(path.relative_to(D))]={str(s):prove(path,Fraction(s)) for s in ("1","0.90","0.85","0.80","0.75")}
print(json.dumps(out,indent=2))
