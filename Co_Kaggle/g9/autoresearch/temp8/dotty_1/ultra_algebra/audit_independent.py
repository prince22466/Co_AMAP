"""Independently replay rational dual combinations and exact interval coverage."""
import argparse,hashlib,json,math
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
from autoresearch.common.geometry import groups
from .eliminate import PIN
from .realscan import make_branch

def bezier(power,lo,hi):
    d=len(power)-1
    # Explicitly substitute t=lo*(1-u)+hi*u into each monomial
    # after homogenizing it by multiplying by ((1-u)+u)^(d-k).
    y=[F(0)]*(d+1)
    for k,c in enumerate(power):
        if not c:continue
        for a in range(k+1):
            t=c*math.comb(k,a)*lo**(k-a)*hi**a
            for b in range(d-k+1):
                y[a+b]+=t*math.comb(d-k,b)
    return [v/math.comb(d,i)for i,v in enumerate(y)]

def upper_bound(panel,G):
    lo,hi=F(panel['lo']),F(panel['hi'])
    assert lo<hi
    c=panel['mode']=='constant'
    m=lambda items:{i:F(w)for i,w in items}
    w0=m(panel['multiplier']if c else panel['left_mult'])
    w1=w0 if c else m(panel['right_mult'])
    assert min([*w0.values(),*w1.values()])>=0
    d=4 if c else 5
    b=[F(0)]*(d+1);center=defaultdict(lambda:[F(0)]*(d+1))
    for j in w0.keys()|w1.keys():
        r,s=w0.get(j,F(0)),w1.get(j,F(0))
        v=F(0) if c else (s-r)/(hi-lo)
        a=r-v*lo
        constraints,rhs,_,_=G.R[j]
        for coef,out in [(rhs,b),*[(h,center[k])for k,h in constraints.items()]]:
            for i,h in enumerate(coef):
                out[i]+=a*h
                if v:out[i+1]+=v*h
    rest=F(0)
    for h in center.values():
        u=bezier(h,lo,hi)
        if min(u)>=0:
            b=[a+G.r*f for a,f in zip(b,h)]
        elif max(u)<=0:
            b=[a-G.r*f for a,f in zip(b,h)]
        else:
            rest+=G.r*max(map(abs,u))
    return max(bezier(b,lo,hi))+rest

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('source',type=Path);z=a.parse_args()
    assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
    x=json.loads(z.source.read_text());n=x['n'];rows=next(r for k,r in groups(z.baseline) if k==n)
    for g in x['records']:
        system,_=make_branch(rows,F(x['target']),g['branch'],g.get('relax_ties',False))
        v=[];point=F(g['arc'][0])
        for q in sorted(g['certified'],key=lambda zz:F(zz['lo'])):
            v.append(upper_bound(q,system))
            assert v[-1]==F(q['upper']) and v[-1]<0
            assert F(q['lo'])==point if not g['unresolved'] and not g['found'] else F(q['lo'])>=point
            point=F(q['hi'])
        if not g['unresolved'] and not g['found']:assert point==F(g['arc'][1])
        print(n,g.get('relax_ties',False),len(v),float(max(v)),len(g['unresolved']))
if __name__=='__main__':main()
