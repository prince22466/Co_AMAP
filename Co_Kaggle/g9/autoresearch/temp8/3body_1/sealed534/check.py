"""One scalar theorem and conditional price. No pose reader or optimization library."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from math import isqrt,ceil
import json,sys

PIN="241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
T=10**15
K=23
def decimal(t,base=T):
    assert isinstance(t,int) and t>=0
    return str(t//base)+'.'+str(t%base).zfill(len(str(base))-1)

def read(path):
    raw=Path(path).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    lines=[line.split(',') for line in raw.decode().splitlines()[1:]]
    L={int(n):F(s)*T for n,s in lines}
    assert sorted(L)==list(range(1,1001)) and all(w.denominator==1 for w in L.values())
    return {i:int(w) for i,w in L.items()}

def module(n,width):
    k,h=divmod(width,T);r=n-k*k
    assert k==isqrt(n) and 0<r<2*k+1 and 0<h<T
    return k,r,h

def theorem(L):
    H=L[534]-K*T
    assert 500000000000000<H<T
    over=[];grid=[];low=[];high=[]
    for n,w in L.items():
        if w>=L[534]:over.append(n);continue
        if w%T==0:
            assert n<=(w//T)**2
            grid.append(n);continue
        k,r,h=module(n,w)
        assert 2*h>=T
        if h<H:
            assert 5*r<=k
            low.append(n)
        else:
            high.append(n)
    assert over==list(range(534,1001))
    avail=sorted(low+high)
    dominated=[(n,m) for n in avail for m in avail if n<m and L[m]<=L[n]]
    # A generic vertical line meeting HN high and LN low modules has
    # floor loss ceil(sum h_i - delta). The strict supremum delta<H/T
    # means x strictly bigger than HN*H/T + LN/2 - H/T, hence floor + 1.
    # All eligible nongrid widths >2; at most eleven fit on a line.
    checked=0
    assert min(L[n] for n in avail)>2*T and L[534]<24*T
    for HN in range(12):
        for LN in range(12-HN):
            minloss=(F(HN-1)*H/T+F(LN,2))//1+1
            assert 2*minloss>=HN+max(0,LN-1)
            checked+=1
    def highnet(n):
        k,r,h=module(n,L[n])
        p=F(h-H,T-H)
        return F(r)-F(k,2)-(F(k)+F(1,2))*p
    assert all(highnet(n)<0 for n in high)
    worst=max(high,key=highnet)
    tight=[n for n in low if 5*(n-isqrt(n)**2)==isqrt(n)]
    assert tight==[228,404] and worst==5
    # 2R-(5R-K)_+ increases through R=4, decreases from R=5.
    near={r:2*r-max(0,5*r-K) for r in range(7)}
    assert max(near.values())==8 and near[5]==8 and 2-5<0
    assert K*K+4==533 and 2*K+1==47
    return dict(scalar_sha256=PIN,strict_threshold=decimal(L[534]),
        excluded_width_ge_threshold=len(over),replaceable_grid=len(grid),
        nongrid=len(avail),dominated_but_checked=dominated,
        min_h=decimal(min(L[n]%T for n in avail)),low=low,high_count=len(high),
        low_tight=tight,high_maximizer=worst,high_maximum=str(highnet(worst)),
        low_nearest_below=[(n,decimal(H-L[n]%T))for n in low if H-L[n]%T<10**9],
        high_nearest_above=[(n,decimal(L[n]%T-H))for n in high if L[n]%T-H<10**9],
        checked_line_types=checked,twice_bonus_bound_by_low_bonus=near,total_bound=K*K+4)

def envelope(mods):
    # Reuse the cost/bonus accounting in diagonal_price; one state per
    # allowed budget and required bonus. A price of 1 means grid fallback.
    tab=[[0]+[T]*62 for _ in range(33)]
    for cost in range(1,33):
        for k,r,h in mods:
            if k+1>cost:continue
            for need in range(1,63):
                tab[cost][need]=min(tab[cost][need],max(h,tab[cost-k-1][max(0,need-r)]))
    return {n:isqrt(n)*T+tab[isqrt(n)+1][n-isqrt(n)**2]for n in range(1,1001)}

def price(L):
    mods=[module(n,w)for n,w in L.items() if w%T]
    assert len(mods)==559
    old=envelope(mods)
    assert all(0<=L[n]-old[n]<10**6 for n in old)
    hypo=L[534]-T//100
    new=envelope(mods+[module(534,hypo)])
    def report(guard):
        a,b=(10**7+1,10**7) if guard else (1,1)
        # 10^-22 root brackets; outward 10^-25 amount rounding.
        lo=hi=0;R=10**22;D=10**25;winners=[]
        for n in old:
            diff=b*old[n]-a*new[n]
            if diff<=0:continue
            winners.append(n)
            u=isqrt(n*R*R)
            lo+=diff*D*R//(T*b*(u+1))
            hi+=ceil(F(diff*D*R,T*b*u))
        assert winners==[534,581,630,681,734,789,967]
        return dict(winners=winners,saving_interval=[decimal(lo,D),decimal(hi,D)])
    return dict(hypothetical_width=decimal(hypo),nominal=report(False),width_times_1_0000001=report(True))

if __name__=='__main__':
    L=read(sys.argv[1] if len(sys.argv)>1 else '../../s13_scalar_spans_only.csv')
    print(json.dumps(dict(theorem=theorem(L),conditional=price(L)),indent=2,sort_keys=True))
