"""Finite exact rational certificate for eight unit squares close to one wall.
This proves a lower bound for arbitrarily oriented squares; no pose inputs.
See README for derivation of the inequalities and ordering argument.
"""
from fractions import Fraction as F
import json
from pathlib import Path
from itertools import product
D=F(114,100)
q=F(92355,100000)
alpha=F(176,1000)  # tan(theta_cut/2)
upper=F(414214,10**6)
sqrt2hi=F(1414214,10**6)
assert upper+1==sqrt2hi and sqrt2hi**2>2
def cs(u): return (1-u*u)/(1+u*u),2*u/(1+u*u)
def parts(a,b,n):
    x=[a+(b-a)*j/n for j in range(n+1)]
    return list(zip(x[:-1],x[1:]))
def certify(n=160):
    low=[]
    for l,h in parts(F(0),alpha,n):
        c0,s0=cs(l); c1,s1=cs(h)
        # Uniform plateau about the probe for all wall distances [h(u),D].
        H=min(c1-q,q-D+(c1-s1)/2)
        assert H>0
        low.append((H,s1/c1,1/c0))
    assert (1+upper)**2>2 and (1+parts(alpha,upper,n)[-1][0])**2<2
    fa=F(99)
    wb=F(99)
    ab=F(99)
    for i,(l,h) in enumerate(parts(alpha,upper,n)):
        c0,s0=cs(l); c1,s1=cs(h)
        # w=c+s increasing up to pi/4, cs=(w*w-1)/2.
        w=c1+s1 if i+1<n else sqrt2hi
        cs_hi=(w*w-1)/2
        # Both corner formulas decrease in w; the plateau increases in angle.
        f=min(1/c0,(w-q)/cs_hi,(w/2+q-D)/cs_hi)
        assert f>=F(981,1000)
        fa=min(fa,f)
        # If this high tile is first/last along the stack, bound from the
        # wall through the entire tile chord by its smaller far-side extent.
        h0=(c0+s0)/2; d=max(q-h0,D-q)
        assert F(1,2)>max(c0,s1)*d
        wall=h0+min((F(1,2)-s1*d)/c0,(F(1,2)-c0*d)/s1)
        wb=min(wb,wall)
        assert wall>=F(1064,1000)
        # If next to a low tile, add the forced gap and the low tile's chord.
        # Replacing actual f by its lower bound is monotone: slope >=1-sin^2(t).
        a=max(F(0),s0-f*cs_hi)
        for H,tan,sec in low:
            delta=(s0/c0-tan)*min(H,a)
            assert delta>=0
            v=f+delta+sec
            if v<ab:ab=v
            assert v>=F(2039,1000),(i,float(v))
    # Enumerate high/low orders. Spend the bonuses on the first and last
    # high tile only (just first for a singleton). Charged neighbors, if
    # any, are distinct and only low. All other gaps are nonnegative.
    costs=[]
    for state in product((False,True),repeat=8):
        kids=[i for i in range(8) if state[i]]
        if not kids:
            costs.append(F(8));continue
        paid=[(kids[0],-1)]
        if len(kids)>1:paid.append((kids[-1],1))
        used=set();cost=F(0)
        for i,k in paid:
            j=i+k
            assert i not in used
            used.add(i)
            if j<0 or j>7:
                cost+=F(1064,1000)
            else:
                assert j not in used and not state[j]
                used.add(j); cost+=F(2039,1000)
        for i in range(8):
            if i not in used:cost+=F(981,1000) if state[i] else 1
        assert cost>8
        costs.append(cost)
    return dict(wall_center_cap=str(D),probe=str(q),tan_half_threshold=str(alpha),
                rational_bins=[n,n],orders=len(costs),
                exact_lower={k:str(v) for k,v in [('high_chord',fa),('high_plus_outer_wall',wb),
                      ('high_plus_low_with_gap',ab),('stack',min(costs)),('stack_if_any_high',min(costs[1:]))]},
                conclusion='No eight unit squares have centers within 1.14 of one wall in a square of side <8.')
if __name__=='__main__':
    out=certify()
    print(out)
    (Path(__file__).parent/'wall_certificate.json').write_text(json.dumps(out,indent=2)+'\n')

