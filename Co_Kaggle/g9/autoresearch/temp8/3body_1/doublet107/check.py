"""Replay a single generated rational packing and endpoint inequalities; no search."""
import csv
import hashlib
import itertools
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

assert __debug__
W, c, s = Q(271,25), Q(45,53), Q(28,53)
P, r, h = c+s, c-s, W-10
assert c*c+s*s == 1 and c>s>0 and s>Q(1,2) and c>h
a, b = 2+h, 1+h
T = W*P
L, R = c+2*s, s+2*c
A = (1-s*(s*b-c-1))/c
B = s*(1+c)+c
D = c*(1+s)+2*s
# Overlap of three t intervals would require 2P below this ceiling.
span = (a+b-2*P+r)/P
assert span < 2
# SW-two and reflected NE-two
assert A < c*(1+s)+s and A < L
assert (R-2*c)/s-c+s < 1 and 2+P>a
assert B < R and R-B<1
assert (c*R-1)/s-1 - (1-s*R)/c == 1/s-1 < 1
# SW-three and reflected NE-three
assert b<2 and 2+P>a
assert c*(2+s)+s*(2-s) > 2*P > D
assert 2*P-D<1 and (2*s*P-2)/c-1 - (1-2*c*P)/s == 1/s-1 < 1
assert s*(2+c)+c == D and s*(1-s+c)+2*c>D

# Each tuple gives a *necessary* sum of terminal lengths plus chain size.
# Cases 22,33 pair the special endpoint with the weakest opposite endpoint.
bounds={}
for caps,left,right,chain in [('22',A,R,11),('23',A,D,11),
                              ('32',D,B,11),('33',2*P,D,10)]:
    cost=left+right+chain
    deficit=cost-T
    assert deficit>0
    count=107-81-sum(map(int,caps))
    assert count in (2*chain-1,2*chain)
    assert (count==2*chain) == (caps[0]==caps[1])
    bounds[caps]=dict(needed=count,chain=chain,minimum_t_cost=str(cost),
                      t_excess=str(deficit),t_excess_display=float(deficit))
assert Q('0.01930')<Q(bounds['22']['t_excess'])<Q('0.01931')

# Interval proof is analytic. Verify the witness directly by all four
# separating-axis normals of each pair, using exact world center coordinates.
I = ((Q(1),Q(0)),(Q(0),Q(1)))
U = ((c,s),(s,-c))
H = Q(1,2)
stock=[(i+H,W-j-H,I) for i in range(8) for j in range(8-i)]
stock += [(W-i-H,j+H,I) for i in range(9) for j in range(9-i)]
assert len(stock)==81
stock += [(H,H,I),(H,H+1,I)]
stock += [(W-i-H,W-j-H,I) for i,j in [(0,0),(1,0),(1,1)]]
assert len(stock)==86
for j,i in enumerate((0,1,2,2,3,4,5,5,6,7)):
    t=L+j+(Q(5,100) if j<6 else Q(18,100))
    v=s*(1+i)-c*(a+i)
    for k in (0,1):
        m,n=t+H,v+H+k
        stock.append((c*m+s*n,s*m-c*n,U))

def rad(axes,e):
    return sum(abs(e[0]*x+e[1]*y) for x,y in axes)/2

assert len(set(stock))==len(stock)==106
walls=[d-rad(axes,e) for x,y,axes in stock
       for d,e in [(x,I[0]),(W-x,I[0]),(y,I[1]),(W-y,I[1])]]
gaps=[max(abs((x-u)*e[0]+(y-v)*e[1])-rad(axes,e)-rad(other,e)
          for e in axes+other)
      for (x,y,axes),(u,v,other) in itertools.combinations(stock,2)]
assert len(walls)==424 and len(gaps)==5565 and min(walls)==min(gaps)==0
report=dict(target_width=str(W),reached=len(stock),total_t_span=str(T),
            v_spread_upper_open=str(span),cap_limits=bounds,
            pairs=len(gaps),touching_pairs=gaps.count(0),
            walls=len(walls),touching_walls=walls.count(0),
            nearest_positive_pair_gap=str(min(g for g in gaps if g)))
if len(sys.argv)>1:
    f=Path(sys.argv[1])
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    assert sha=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    with f.open() as fp:
        sides={r['n']:r['L'] for r in csv.DictReader(fp) if r['n'] in ('106','107')}
    assert Q(sides['106'])<W<Q(sides['107'])
    report.update(s13_spans_sha256=sha,scalar_reference=sides)
print(json.dumps(report,indent=2,sort_keys=True))
