"""One exact arithmetic check; no poses or fits."""
from fractions import Fraction as F
from math import isqrt,ceil
from pathlib import Path
from hashlib import sha256
import sys,json
def root(n):
    v=10**14
    r=isqrt(n*v*v)
    return F(r,v), F(r+1,v)
W=F('11.667')
p,P=[v/2 for v in root(7)]
d,D=[v/2 for v in root(2)]
r,R=[v/7 for v in root(7)]
c,C=[v/4 for v in root(14)]
s,S=d/2,D/2
z,Z=5+5*p,5+5*P
e=F('.038')
B=(W-5)*D-F(1,2)
assert 6+8*D<W and 8*D<W/2 and 0<W-Z<W-z<1-(P+F(1,2))/2
assert 3+(P+F(1,2))/2<z-6 and 10<z and W-z<F('.053')
# The upper notch bound: for q=4 debt >=1-c_rail.
assert 1-(P+F(1,2))/2 > W-z and F(7,8)-(p+F(1,2))/2 < F(1,2)
assert D*(W-z)+F('.0001')<e
assert B<F('4.5')-F('.0001')
# Nominal weight of a complete rail chord is valid up to the eight cut lines.
assert F('3.5001')+e+S/2 < F('4.5')*c
assert F('3.9')+e<F('4.5')*c and 3*D+e+F('3.9')*R<F('3.9')
assert 4*D+2*e-7*r < 1/C and 2*e<1/C
# Bound by rounding every term outward in each free interval.
def upper(a,lo,hi):return a*(lo if a<0 else hi)
lines=[F(i,2)for i in [-7,-5,-3,-1,1,3,5,7]]
rows={b:[max(0,(B+upper(-b,d,D)+upper(x,r,R)+e-1/(2*C))//1)for x in lines]for b in (-3,-1,1,3)}
tot={k:sum(v)for k,v in rows.items()}
inter={j:(2*j*D+2*e-1/C)//1 for j in (1,2,3)}
assert tot=={-3:43,-1:31,1:20,3:9} and inter=={1:0,2:1,3:3}
para={1:0,2:0,3:0,4:0}
for mask in range(1,16):
    b=[2*i-3 for i in range(4)if (mask>>i)&1]
    k=len(b)
    cap=tot[-b[0]]+tot[b[-1]]+8*sum(inter[(y-x)//2]for x,y in zip(b,b[1:]))+9*k
    para[k]=max(cap,para[k])
opp=[(6*D+upper(2*x,r,R)+2*e-1/C)//1 for x in lines]
mixed=2*tot[3]+sum(opp)+18
assert para=={1:61,2:60,3:56,4:54} and mixed==58
assert (2*B)//1==8
raw=Path(sys.argv[1] if len(sys.argv)>1 else '../../s13_scalar_spans_only.csv').read_bytes()
assert sha256(raw).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
L={int(k):F(v)for k,v in (l.split(',')for l in raw.decode().splitlines()[1:])}
assert L[124]<W<L[125]
# Price the hypothetical via diagonal closure, allowing repeated copies
# and old helpers; recompute the old DP from all scalar modules.
def table(fresh):
    arms=[(isqrt(n)+1,n-isqrt(n)**2,w-isqrt(n))for n,w in L.items() if w%1]
    if fresh:arms.append((12,4,W-11))
    A=[[F(0)]+[F(1)]*62 for _ in range(33)]
    for a in range(1,33):
        for weight,n,h in arms:
            if a<weight:continue
            for b in range(1,63):
                A[a][b]=min(A[a][b],max(h,A[a-weight][max(b-n,0)]))
    return {n:isqrt(n)+A[isqrt(n)+1][n-isqrt(n)**2]for n in L}
old,new=table(False),table(True)
dl={n:old[n]-new[n]*F('1.0000001')for n in L}
price=sum((a/root(n)[1] for n,a in dl.items() if a>0),F(0))
targets=sorted(n for n,v in dl.items()if v>0)
assert targets==[125,537,584] and price>F('.0035')
print(json.dumps(dict(positive_rail_width=[str(z),str(Z)],top_intervals=rows,inner_slots=inter,
        opposite_intervals=opp,parallel_caps=para,mixed_cap=mixed,no_rail_cap=64,
        full_max=124,hypothetical_targets=targets,guarded_hypothetical_lower_1e12=price*10**12//1),
        indent=2,sort_keys=True))
