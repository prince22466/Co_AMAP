"""Reproduce the fixed rational overlap registration, not a pose search."""
from fractions import Fraction as F
from itertools import combinations
import json

h = F(4,7)
L, W = 7+h, 11+h
H, J = F(1,2), F(7,10)
U = (F(4,5), F(3,5))
V = (F(-3,5), F(4,5))
O = ((1,0),(0,1))
D = ((-U[0],U[1]), (-V[0],V[1]))

def dot(p,q):
    return sum(a*b for a,b in zip(p,q))

def support(ax,tile):
    return sum(abs(dot(ax,b)) for b in tile[1])*H

def check(tiles,width,relax=False):
    clashes = []
    assert all(support(ax,t)<=dot(ax,t[0])<=width-support(ax,t)
               for t in tiles for ax in O)
    for a,b in combinations(tiles,2):
        delta = (a[0][0]-b[0][0],a[0][1]-b[0][1])
        if not any(abs(dot(ax,delta))>=support(ax,a)+support(ax,b)
                   for ax in a[1]+b[1]):
            clashes.append((a,b))
    if relax:return clashes
    assert not clashes, clashes
    return dict(count=len(tiles),pairs=len(tiles)*(len(tiles)-1)//2,walls=4*len(tiles))

def unit(x,y):
    return ((x+H,y+H),O)

def reverse(t,s):
    return ((s-t[0][0],s-t[0][1]),t[1])

def oblique(u,v):
    return ((L-(4*u-3*v)/5,(3*u+4*v)/5),D)

def translate(t):
    return ((4+t[0][0],4+t[0][1]),t[1])

def add(p,x,y):
    return (p[0]+x,p[1]+y)

def right(t):
    return add(t[0],J,F(1,10))

def top(t):
    return add(t[0],F(-1,10),J)

def vertex(t,p):
    d = tuple(x-y for x,y in zip(p,t[0]))
    assert all(abs(dot(ax,d))==H for ax in t[1])
    return p

def interior(t,p):
    d = tuple(x-y for x,y in zip(p,t[0]))
    return all(abs(dot(ax,d))<H for ax in t[1])

# A formula only; unit-bearing tooth offsets motivated by the m=7 contact recipe.
tip = oblique(F(53,10)-F(4,21),F(79,35))
wing = oblique(F(43,10)-F(4,21),F(137,70))
teeth = [
    oblique(F(33,10)-F(4,21),F(123,70)),
    oblique(F(33,10),F(53,70)),
    wing, oblique(F(43,10),F(67,70)), oblique(F(43,10),-F(3,70)),
    tip, oblique(F(53,10),F(44,35)), oblique(F(33,10),-F(17,70))]
tilted = teeth + [reverse(t,L) for t in teeth]
corner = [unit(i,j) for i in range(4) for j in range(4-i)] + [unit(3,1)]
side = [unit(i,L-1-j) for i in range(3) for j in range(3-i)]
upright = corner+side+[reverse(t,L) for t in corner+side]
source = upright+tilted
def removed(t):
    return t[1]==O and all(4+H<=x<=L-H for x in t[0])
second = [translate(t) for t in source]
kept = [t for t in source+second if not removed(t)]
assert len(kept)==84
fills = [unit(i,L+j) for i in range(4) for j in range(4)]
fixed = kept + fills + [reverse(t,W) for t in fills]
assert len(fixed)==116 and sum(t[1]==O for t in fixed)==84
assert tip in fixed and wing in fixed and reverse(tip,W) in fixed and unit(7,5) in fixed
clashes = check(fixed,W,True)
assert clashes==[(unit(6+h,3+h),unit(7,4)),(unit(3+h,6+h),unit(4,7))]
reduced = [t for t in fixed if t not in (unit(7,4),unit(4,7))]
assert len(reduced)==114
blockers=[tip,wing,reverse(tip,W),unit(7,5)]
assert all(t in reduced for t in blockers)
report = dict(source=check(source,L),second_in_box=check(second,W),
              nominal=dict(count=len(fixed),pairs=116*115//2,walls=464,
                       overlapping_lower_left=[[[str(x-H) for x in t[0]] for t in pair]
                                for pair in clashes]),
              reduced=check(reduced,W),required_blockers=check(blockers,W))

a,b,c,d=F(4),F('4.89'),F('5.84'),L-1
assert all(0<y-x<1 for x,y in [(a,b),(b,c),(c,d)])
p=F('4.92')
assert b<p<a+1 and d<W-p<c+1
assert interior(tip,(p,p)) and interior(reverse(tip,W),(W-p,W-p))
r,s=vertex(tip,right(tip))
u,v=vertex(wing,right(wing))
m,n=vertex(reverse(tip,W),tuple(W-x for x in top(tip)))
assert b<s<a+1 and r<b+1  # middle-low must x>=r
assert c<u<r+1 and v<a+1  # hence y>=v
assert d<m<c+1 and c<n   # high-middle must y<=n-1
assert b+1>5 and c<6 and d<8 # horizontal forced by [7,8]x[5,6]
assert 6-r<1 and (n-1)-v<1
report['overlap_pocket']=dict(lower_left_cuts=list(map(str,(a,b,c,d))),
                              decisive_vertices=[[str(x),str(y)] for x,y in [(r,s),(u,v),(m,n)]],
                              max_dx=str(6-r),max_dy=str(n-1-v),upright_upper=6,required=7)
print(json.dumps(report,indent=2,sort_keys=True))
