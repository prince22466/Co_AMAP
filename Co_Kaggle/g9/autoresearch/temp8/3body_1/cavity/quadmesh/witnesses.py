"""Small covering subset of the existing marker stencil.
Emit 100 distinct strict marker charges per phase; no packing reconstruction.
Uses the actual decimal centers, independently of check.py's nominal centers.
"""
from fractions import Fraction as F
import csv
import json
import sys
from pathlib import Path

# Greedy cover selected once from the archived 16x16 matrix, not a phase fit.
COVER=[(3,0),(3,8),(10,0),(10,7),(12,11),(13,3),
       (5,11),(4,6),(12,4),(12,12),(4,14),(13,11)]
if not all(any((i-a)%16<7 and (j-b)%16<7 for i,j in COVER)
           for a in range(16) for b in range(16)):
    raise ValueError('uncovered cyclic phase block')
with (Path(sys.argv[1])/'interlock.csv').open() as f:
    tiles=list(csv.DictReader(f))

out=[]
for i,j in COVER:
    u=(i+F(1,37))/16
    v=(j+F(1,59))/16
    site={}
    for tile in tiles:
        x,y=F(tile['x']),F(tile['y'])
        c,s=(F(12,13),F(5,13)) if F(tile['angle']) else (F(1),F(0))
        left=(x-u)//1
        bottom=(y-v)//1
        for a in (left,left+1):
            for b in (bottom,bottom+1):
                X,Y=a+u-x,b+v-y
                if max(abs(X*c+Y*s),abs(Y*c-X*s))<F(1,2)-F(1,10**11):
                    if (a,b) in site:raise ValueError('duplicate marker')
                    site[a,b]=int(tile['square_id'])
    if len(site)<100:raise ValueError('insufficient strict charges')
    out.append(dict(index=[i,j],offset=[str(u),str(v)],
        first_100_integer_xy_tile=[[a,b,site[a,b]] for a,b in sorted(site)[:100]]))
print(json.dumps(out,separators=(',',':')))
