"""Blind port decoder. Inputs: three signed inward normals and optional AB bin only."""
from fractions import Fraction as Q

def det(a,b):
    return a[0]*b[1]-a[1]*b[0]

def predict(normals, ab_bin=None):
    if len(normals)!=3 or any(x*x+y*y!=1 for x,y in normals):
        raise ValueError("three signed exact unit normals required")
    # Positive tangent follows inner-face start corner toward the next contact.
    tangents=[(y,-x) for x,y in normals]
    # Null vector of the two equations sum(d_i * tangent_i) = 0.
    k=[det(tangents[(i+1)%3], tangents[(i+2)%3]) for i in range(3)]
    if not all(x>0 for x in k):
        raise ValueError("not a positive noncollinear three-face loop")
    ratios=[v/k[0] for v in k]
    # Distinct start corner is not the previous face's zero-length contact.
    # Report conservative closed intervals; true ports also satisfy d_i>0.
    lo,hi=Q(0),min(1/q for q in ratios)
    if ab_bin is not None:
        a,b=ab_bin
        if not (0<=a<=b<=1): raise ValueError("invalid observed AB interval")
        lo,hi=max(a,lo),min(b,hi)
    if lo>hi: raise ValueError("inconsistent observation")
    return [(lo*r,hi*r) for r in ratios]

def representative(normals, intervals):
    # Choose the center of the predicted feasible scale interval, not oracle lengths.
    tangents=[(y,-x) for x,y in normals]
    starts=[]; p=(Q(0),Q(0))
    for (a,b),t in zip(intervals,tangents):
        d=(a+b)/2
        starts.append(p)
        p=tuple(p[j]+d*t[j] for j in range(2))
    if p!=(0,0): raise AssertionError("cycle did not close")
    return starts
