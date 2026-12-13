"""Exact generic-grid marker accounting for a centered diamond register."""
from fractions import Fraction as F
from itertools import product
import json

def diamond_index(x):
    # floor(11/2+x/sqrt(2)); compare x with half-integer multiples of sqrt(2)
    def lt(k):
        t=F(k)-F(11,2)
        assert t
        if x>=0>t:return False
        if t>=0>x:return True
        assert x*x!=2*t*t
        return x*x<2*t*t if t>0 else x*x>2*t*t
    return next(k-1 for k in range(-20,22) if lt(k))

def run(width,far):
    W=F(width)
    credits=[[8]*11 for _ in range(11)]
    full=[]
    for a0,b0 in [(far,'0'),('.125','.055')]:
        for s,t in product((-1,1),repeat=2):
            a,b=F(a0)*s,F(b0)*t
            p,q=(W-14+a+b)/2,(W-14+a-b)/2
            # Every upright contains a point of each grid strictly inside.
            assert W-15<min(p,q)<=max(p,q)<1
            owned=0
            for i,j in product(range(15),repeat=2):
                u=diamond_index(i+j-14+a)
                v=diamond_index(i-j+b)
                if 0<=u<11 and 0<=v<11:
                    credits[u][v]-=1
                    owned+=1
            full.append(121-owned)
    row_bounds=[]
    for i,rr in enumerate(credits):
        required=2<=i<=8
        values=[sum(rr[l:h+1]) for l in range(11) for h in range(l,11)
                if not required or l<=2 and h>=8]
        if not required: values.append(0)
        row_bounds.append(max(values))
    return dict(width=width,far_phase=far,per_grid_full_core_credit=full,
                per_row_eight_grid_upper=row_bounds,
                axis_cap=225+sum(row_bounds)//8)

a=run('15.773174593052038','.225')
b=run('15.7781745930520376','.210')
assert a['axis_cap']==232 and a['per_grid_full_core_credit']==[1]*4+[8]*4
assert b['per_grid_full_core_credit']==[8]*8
print(json.dumps(dict(material=a,incumbent=b),indent=2,sort_keys=True))
