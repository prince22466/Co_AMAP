"""Independent exact check of the two declared 98-tile assemblies and marker gate.
No search for poses. The marker proof uses the actual union, not the hulls.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
import csv
import hashlib
import io
import json
import math
import sys

import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle

PAD=F(10000007,10000000)
TOP=F(1145,156)
TARGET=F(35,2)
EPS=F(1,10**13)
# Every entry including the upright one has integer norm 13.
AXES=(((13,0),(0,13)),((12,5),(-5,12)))


def need(test,msg):
    if not test: raise ValueError(msg)


def canonical(extra):
    # Reconstruct independently: upright columns end at b+j/2,
    # bottom-leftward from i=6 to i=j+1. Tilted row i begins at
    # (h+i,h+3i/2) and advances by (12,5)/13.
    first=[]
    for i in range(7):
        for j in range(7):
            if i>j:
                p=F(2*j+1,2),TOP+F(j,2)-F(1,2)-(6-i),0
            else:
                p=F(17,26)+i+(j-i)*F(12,13), F(17,26)+F(3*i,2)+(j-i)*F(5,13),1
            first.append(p)
    height=2*TOP+F(5,2)+extra
    both=first+[(6-x,height-y,t) for x,y,t in first]
    return [(x*PAD,y*PAD,t) for x,y,t in both]


def half(t):
    return F(17 if t else 13,26)


def dimensions(p):
    def span(k):
        return max(z[k]+half(z[2]) for z in p)-min(z[k]-half(z[2]) for z in p)
    return span(0),span(1)


def all_sat(p):
    # Use integer arithmetic at a common center denominator D.
    D=math.lcm(*(v.denominator for x,y,t in p for v in (x,y)))
    q=[(int(x*D),int(y*D),t) for x,y,t in p]
    smallest=None
    for (x,y,t),(a,b,r) in combinations(q,2):
        axes=AXES[t]+AXES[r]
        # Multiply center projection minus full support by 2*13^2*D.
        best=max(26*abs(u*(x-a)+v*(y-b))-D*sum(abs(u*h+v*k) for h,k in axes)
                 for u,v in axes)
        smallest=best if smallest is None else min(smallest,best)
    margin=F(smallest,338*D)
    need(margin>6*EPS,'no SAT clearance')
    return margin


def atan_bounds():
    # atan(5/12) alternating series, first omitted term bounds remainder.
    z=F(5,12)
    high=sum((-1)**i*z**(2*i+1)/(2*i+1) for i in range(21))
    return high-z**43/43,high


def read_route(raw,key,p):
    source=raw if key=='decimal' else pd.read_csv(io.StringIO(raw),
        float_precision='round_trip' if key=='round_trip' else None).to_csv(index=False)
    rows=list(csv.DictReader(io.StringIO(source)))
    need(len(rows)==98 and [int(r['square_id']) for r in rows]==list(range(98)),'count')
    lo,hi=atan_bounds()
    for (x,y,t),r in zip(p,rows):
        X,Y,theta=[F(r[field]) for field in ('x','y','angle')]
        need(max(abs(X-x),abs(Y-y),abs(theta-t*lo),abs(theta-t*hi))<EPS,'CSV error budget')
    _,_,L,why=evaluate_single_puzzle(98,rows)
    need(why=='ok' and abs(F(L)-max(dimensions(p)))<4*EPS, why)
    return L


def arm(path,extra):
    p=canonical(extra)
    X,Y=dimensions(p)
    need(X==6*PAD+F(17,13)*(PAD+1),'width')
    need(Y==(F(670,39)+extra)*PAD-F(17,13)*(PAD-1),'height')
    need((max(X,Y)+4*EPS<TARGET) if not extra else (Y-4*EPS>TARGET),'W control')
    raw=path.read_text()
    margin=all_sat(p)
    sides={key:read_route(raw,key,p) for key in ('decimal','round_trip','default')}
    # Exact Q side check: for 0<=x<=6 the active upper edge is b+x/2.
    # Both lower affine bounds are strictly below the opposing upper edge.
    h=F(1,2)-extra
    for x in (0,6):
        need(max(F(5,12)*x-F(25,156),F(29,2)*(x-F(25110017577,3770000000)/PAD))
             < TOP+F(x,2)-h, 'hull seam')
    return dict(count=len(p), pairs=math.comb(len(p),2), min_SAT=str(margin),
                width=str(X),height=str(Y),fits_17_50=max(X,Y)<TARGET,
                nominal_hull_overlap=str(6*h),dilated_hull_overlap=str(6*h*PAD**2),
                csv_sha256=hashlib.sha256(raw.encode()).hexdigest(),v20_sides=sides)


def marker_stencil(p):
    # Count distinct markers strictly within actual squares. Require
    # extra clearance so this also holds for the three checked serializations.
    positions=[[(F(i)+F(1,d))/16 for i in range(16)] for d in (37,59)]
    D=math.lcm(*(v.denominator for x,y,t in p for v in (x,y)),
               *(v.denominator for part in positions for v in part), EPS.denominator)
    threshold=13*(D//2-4*int(D*EPS))
    # A point this far inside both nominal support intervals remains inside:
    # center perturbation projects by <2 EPS and rotation costs <EPS since
    # its center distance is <=sqrt(1/2). Strict, no boundary count.
    shape=[(int(x*D),int(y*D),AXES[t]) for x,y,t in p]
    matrix=[]
    for xp in positions[0]:
        row=[]
        for yp in positions[1]:
            a,b=int(D*xp),int(D*yp)
            seen=set()
            for X,Y,basis in shape:
                l=(X-a)//D;r=(Y-b)//D
                # A center's unit square has half-width <1 on either axis.
                for i in (l,l+1):
                    for j in (r,r+1):
                        dx=i*D+a-X;dy=j*D+b-Y
                        if all(abs(dx*u+dy*v)<threshold for u,v in basis):
                            need((i,j) not in seen,'double charge')
                            seen.add((i,j))
            row.append(len(seen))
        matrix.append(row)
    blocks=[max(matrix[(a+i)%16][(b+j)%16] for i in range(7) for j in range(7))
            for a in range(16) for b in range(16)]
    bound=min(blocks)
    return dict(stencil=matrix,cyclic_blocks=len(blocks),blocks_without_98=sum(x<98 for x in blocks),
                guaranteed_pair_charge=bound,
                upper_upright=17**2-bound,upper_total=98+17**2-bound,
                gate='excluded' if bound>=98 else 'inconclusive')


if __name__=='__main__':
    root=Path(sys.argv[1])
    result=dict(interlock=arm(root/'interlock.csv',F(0)),
                control=arm(root/'control.csv',F(1,2)),
                marker_gate=marker_stencil(canonical(F(0))))
    print(json.dumps(result,indent=2))
