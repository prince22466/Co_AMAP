"""Numerical event phase selector for fixed valid convex obstacles, not a certificate."""
from bisect import bisect_right
from collections import defaultdict
from math import ceil, floor

EPS=1e-10
KNOT=1e-12

def unique(seq):
    out=[]
    for x in sorted(seq):
        if not out or x-out[-1]>KNOT:
            out.append(x)
    return out

def value(line, y):
    m,x,anchor=line
    return x+m*(y-anchor)

def shifted(line, dx):
    m,x,y=line
    return m,x+dx,y

def crossing(l,r,y0,y1,target):
    # Work locally rather than subtracting affine intercepts at y=0.
    z0=value(r,y0)-value(l,y0)-target
    z1=value(r,y1)-value(l,y1)-target
    if (z0<0<z1) or (z1<0<z0):
        return y0+(y1-y0)*(-z0)/(z1-z0)
    return None

def edges(poly, flip=False):
    a=[(y,x) if flip else (x,y) for x,y in poly]
    out=[]
    for (x,y),(X,Y) in zip(a,a[1:]+a[:1]):
        if abs(Y-y)>KNOT:
            out.append((min(y,Y),max(y,Y),((X-x)/(Y-y),x,y)))
    return out

def cross_section_profile(polys, side, flip=False):
    template=[edges(p,flip) for p in polys]
    knots=unique([0,side]+[min(side,max(0,y)) for q in template for a,b,_ in q for y in (a,b)])
    arr=[]
    for lo,hi in zip(knots,knots[1:]):
        if hi-lo<=KNOT:continue
        middle=(lo+hi)/2
        occupied=[]
        for q in template:
            sides=[e for a,b,e in q if a<middle<b]
            if not sides:continue
            if len(sides)!=2:raise ValueError("need convex polygons and generic slab")
            sides.sort(key=lambda e:value(e,middle))
            occupied.append((shifted(sides[0],EPS),shifted(sides[1],-EPS)))
        # A tiny inward chord can switch on/off even inside a vertex slab.
        verts=unique([lo,hi]+[x for a,b in occupied if (x:=crossing(a,b,lo,hi,0)) is not None])
        for p,q in zip(verts,verts[1:]):
            middle=(p+q)/2
            active=[(a,b) for a,b in occupied if value(a,middle)<value(b,middle)]
            active.sort(key=lambda e:value(e[0],middle))
            wall0,wall1=(0,0,0),(0,side,0)
            gaps=list(zip([wall0]+[z[1] for z in active],[z[0] for z in active]+[wall1]))
            if any(value(b,middle)-value(a,middle)<-EPS for a,b in gaps):
                raise ValueError("overlapping obstacles or out-of-box input")
            changes=[p,q]
            for a,b in gaps:
                k,m=sorted((value(b,p)-value(a,p),value(b,q)-value(a,q)))
                for t in range(max(1,ceil(k)),floor(m)+1):
                    if (z:=crossing(a,b,p,q,t)) is not None:changes.append(z)
            cuts=unique(changes)
            for x,y in zip(cuts,cuts[1:]):
                j=(x+y)/2
                count=sum(max(0,floor(value(b,j)-value(a,j))) for a,b in gaps)
                arr.append((x,count))
    return arr

def phase_intervals(polys, side, flip=False):
    profile=cross_section_profile(polys,side,flip)
    x,cap=zip(*profile)
    poles=unique([0,1,side%1]+[z%1 for z in x])
    ans=[]
    for a,b in zip(poles,poles[1:]):
        p=(a+b)/2
        count=ceil(side-p)
        total=sum(cap[bisect_right(x,p+j)-1] for j in range(count))
        if ans and ans[-1][2:]==(count,total):
            ans[-1]=(ans[-1][0],b,count,total)
        else:
            ans.append((a,b,count,total))
    return ans

def summarize(intervals, lines):
    a=[(l,r,cap) for l,r,k,cap in intervals if k==lines]
    minimum=min(q for _,_,q in a)
    good=sum(r-l for l,r,q in a if q==minimum)
    size=sum(r-l for l,r,_ in a)
    candidates=sorted(((l+r)/2,r-l) for l,r,q in a if q==minimum)
    return {"minimum":minimum,"fraction_of_class_at_min":round(good/size,8),
            "interior_candidate_witnesses":[round(p,10) for p,_ in candidates],
            "bands":[[round(l,10),round(r,10),q] for l,r,q in a]}

def unit_square(x,y,c,s):
    return [(x+(.5*(i*c-j*s)),y+(.5*(i*s+j*c))) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
