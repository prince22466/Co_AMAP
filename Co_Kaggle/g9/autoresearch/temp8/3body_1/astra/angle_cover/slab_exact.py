"""One-axis baseline; exact enumeration of all translations, at a fixed rational half-angle."""
from fractions import Fraction as F
import math
def poly(L,t):
 c=(1-t*t)/(1+t*t);s=2*t/(1+t*t);H=(L-c-s)/2
 return [(H*(c*x-s*y),H*(s*x+c*y)) for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]
def lengths(P,phase):
 xmin,xmax=min(x for x,y in P),max(x for x,y in P)
 out={}
 for j in range(math.floor(xmin)-2,math.ceil(xmax)+1):
    lo,hi=phase+j,phase+j+1;ys=[]
    # When one boundary merely touches an extreme we allow that slab to 
    # ignore the degenerate projection, to favor (not handicap) this baseline.
    if hi<=xmin or lo>=xmax:continue
    for (x,y),(xx,yy) in zip(P,P[1:]+P[:1]):
        if lo<=x<=hi:ys.append(y)
        if x==xx:continue
        for u in (lo,hi):
            if min(x,xx)<=u<=max(x,xx):ys.append(y+(yy-y)*(u-x)/(xx-x))
    if ys:out[j]=max(ys)-min(ys)
 return out
def one(L,t):
 P=poly(L,t);v=sorted({F(0),F(1)}|{x%1 for x,y in P});e=set(v)
 for lo,hi in zip(v,v[1:]):
    a=(2*lo+hi)/3;b=(lo+2*hi)/3;u=lengths(P,a);v2=lengths(P,b)
    for j in u:
        m=(v2[j]-u[j])/(b-a)
        if not m:continue
        z=u[j]-m*a;y1,y2=sorted((m*lo+z,m*hi+z))
        for k in range(math.ceil(y1),math.floor(y2)+1):
            t0=(k-z)/m
            if lo<t0<hi:e.add(t0)
 E=sorted(e);E+= [(a+b)/2 for a,b in zip(E,E[1:])]
 # On open intervals the capacity floor(span)+1 is constant.
 def val(p):return sum(math.floor(y)+1 for y in lengths(P,p).values())
 return min((val(p),str(p)) for p in E),len(E)
if __name__=='__main__':print(one(F('14.990'),F(87,2000)))
