"""One fixed arithmetic construction. No input packings or optimizer."""
from fractions import Fraction as F
from itertools import combinations
from math import lcm
import json

class Q:
    def __init__(self,a,b=0): self.a,self.b=(a.a,a.b) if isinstance(a,Q) else (F(a),F(b))
    def __neg__(self): return Q(-self.a,-self.b)
    def __add__(self,z):
        z=Q(z);return Q(self.a+z.a,self.b+z.b)
    __radd__=__add__
    def __sub__(self,z):return self+(-Q(z))
    def __rsub__(self,z):return Q(z)+(-self)
    def __mul__(self,z):
        z=Q(z);return Q(self.a*z.a+7*self.b*z.b,self.b*z.a+self.a*z.b)
    __rmul__=__mul__
    def __gt__(self,z):return Q(z)<self
    def __lt__(self,z):
        a,b=(self-z).a,(self-z).b
        return sign(a,b)<0

def sign(a,b):
    if b<0:return -sign(-a,-b)
    if a>=0:return int(a>0 or b>0)
    return 1 if 7*b*b>a*a else -1

L=Q(0,F(52,7)); D=L-17; p=Q(0,F(1,2)); q=F(1,2)
c,s=(p+q)*q,(p-q)*q; C=Q(F(4,3),F(1,3))
assert 0<D*q-p and 4<p*D+q and q<C*(p+D*q-p-1)
items=[]
def put(x,y,tilted=False,mirror=True):
    items.append((Q(x),Q(y),int(tilted)))
    if mirror:items.append((L-x,L-y,int(tilted)))
for i in range(16):
    for j in range(16-i): put(i+q,L-j-q)
for u in range(3,14):
    # i=floor((u+.5-sD)/p); an index formula, not a center search.
    i=0
    while not (u+q < (i+1)*p+s*D):i+=1
    t=u-i*p-s*D
    assert 1<=i<=16 and not t<-q and t<p-q
    vtop=c*D+i*q+min(Q(q),max(Q(0),C*(t-q)))
    for j in range(4):
        v=vtop-q-j
        put(c*u-s*v,s*u+c*v,True,u<13)
assert len(items)==356
for i,j in [(0,0),(0,1),(0,2),(1,0)]:put(i+q,j+q)
assert len(items)==364
# Terminal upright caps. h is lower-left maximum u, not physical width.
h=Q(F(5,2))-p
assert 2<D and D<3 and 2*s<h and c<h and h<2*c and h<c+s
# Exact integer SAT in the basis 1,sqrt(7). All supports on the four
# normals are 1 for like pairs or (1+p)/2 for mixed pairs.
R=lcm(*(x.denominator for X,Y,_ in items for t in (X,Y) for x in (t.a,t.b)),28)
def code(x):
    assert (x.a*R).denominator==(x.b*R).denominator==1
    return (int(x.a*R),int(x.b*R))
def fits(d,rad):
    return sign(d[0]-rad[0],d[1]-rad[1])>=0 or sign(-d[0]-rad[0],-d[1]-rad[1])>=0
for X,Y,k in items:
    r=(p if k else Q(1))*q
    assert all(not x<r for x in (X,Y,L-X,L-Y))
units=[(code(x),code(y),k) for x,y,k in items]
for ((a,b),(e,f),k),((g,i),(j,l),m) in combinations(units,2):
    x,y,z,w=a-g,b-i,e-j,f-l
    r=(R,0) if k==m else (R//2,R//4)
    if k*m==0 and (fits((x,y),r) or fits((z,w),r)):continue
    assert k or m
    # 4u=(sqrt(7)+1)x+(sqrt(7)-1)y, 4v=-(sqrt(7)-1)x+(sqrt(7)+1)y.
    t=(4*r[0],4*r[1])
    assert fits((x-z+7*(y+w),y-w+x+z),t) or fits((x+z+7*(w-y),y+w+z-x),t)
print(json.dumps(dict(width='52/sqrt(7)',count=len(items),upright_banks=272,
                      tilted=84,terminal_uprights=[4,4],walls=4*364,
                      exact_pairs=364*363//2,basis_denominator=R),sort_keys=True))
