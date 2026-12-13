"""Exact superset of phase-shifted center cells at a fixed half-angle; uses only stdlib."""
from fractions import Fraction as F
import math
def data(side,lo,hi,q,px4,py4):
    lo,hi=F(lo),F(hi); t=(lo+hi)/2
    # t=tan(theta/2); every bearing in [lo,hi] rotates at most (hi-lo) radians to midpoint.
    # After rigidly rotating everything the bounding sides are <= L*(1+hi-lo).
    L=F(side)*(1+hi-lo); c=(1-t*t)/(1+t*t);s=2*t/(1+t*t)
    H=(L-c-s)/2
    # Chosen centers in grid of pitch 1/q; reject a cell using two signed pairs of
    # exact separating-axis tests. Include touching cells on both sides.
    M=4*q*(H+(c+s)/(2*q))
    K=4*q*(H*(c+s)+F(1,2*q))
    D=math.lcm(c.denominator,s.denominator,M.denominator,K.denominator)
    C,S,B,K=[int(a*D) for a in (c,s,M,K)]
    n=math.ceil(F(K,D)/4)+2
    out=[]
    for i in range(-n,n+1):
        x=4*i+px4
        if abs(x)*D>K:continue
        for j in range(-n,n+1):
            y=4*j+py4
            if (abs(y)*D<=K and abs(C*x+S*y)<=B and abs(-S*x+C*y)<=B):out.append((i,j))
    return out
