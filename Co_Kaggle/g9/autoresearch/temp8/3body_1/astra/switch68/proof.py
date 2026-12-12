"""Reproduce the two-switch phase/capacity gate. All geometry arithmetic is in Q(sqrt(2))."""
import csv,hashlib,json,sys
from fractions import Fraction as F
from decimal import Decimal
from functools import total_ordering
from pathlib import Path
@total_ordering
class Q:
    def __init__(self,a=0,b=0):
        self.a,self.b=(a.a,a.b)if isinstance(a,Q)else(F(a),F(b))
    def __add__(self,z):
        z=Q(z);return Q(self.a+z.a,self.b+z.b)
    __radd__=__add__
    def __neg__(self):return Q(-self.a,-self.b)
    def __sub__(self,z):return self+-Q(z)
    def __rsub__(self,z):return Q(z)+-self
    def __mul__(self,z):
        z=Q(z);return Q(self.a*z.a+2*self.b*z.b,self.a*z.b+self.b*z.a)
    __rmul__=__mul__
    def __truediv__(self,z):
        z=Q(z);conj=Q(z.a,-z.b);n=z.a*z.a-2*z.b*z.b;t=self*conj;return Q(t.a/n,t.b/n)
    def __rtruediv__(self,z):return Q(z)/self
    def __eq__(self,z):
        z=Q(z);return (self.a,self.b)==(z.a,z.b)
    def __lt__(self,z):
        a,b=(self-Q(z)).a,(self-Q(z)).b
        if b==0:return a<0
        if b>0:return a<0 and a*a>2*b*b
        return a<=0 or 2*b*b>a*a
    def __abs__(self):return self if self>=0 else -self
    def __str__(self):return f'{self.a} + ({self.b})sqrt(2)'
def need(v,m):
    if not v:raise ValueError(m)
def floor(x):
    # Small exact counts, no float rounding.
    n=0
    while n+1<=x:n+=1
    while n>x:n-=1
    return n
def cap(l,h):return max(0,1+floor(h-l))
P=Q(0,1);half=Q(1)/2;W=Q('8.780')
def source(f):
    need(hashlib.sha256(f.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source')
    rows=[]
    with f.open()as fh:
        for r in csv.DictReader(fh):
            if r['n']=='67':rows.append(r)
            if len(rows)==67:break
    need([int(r['square_id'])for r in rows]==list(range(67)),'row ids')
    zz=[(Q(r['x']),Q(r['y']),Decimal(r['angle']))for r in rows];need(all(t==0 for x,y,t in zz[:58]),'upright input')
    need(all(abs(t-Decimal('0.7853981633974483'))<Decimal('1e-14')for x,y,t in zz[58:]),'tilted input')
    L0=8+1/P;tol=Q('0.00000001');test=[]
    for i in range(7):
        for j in range(7-i):test.append((-L0/2+half+j,L0/2-half-i))
    expect=[*test,(L0/2-half,L0/2-half),*[(-x,-y) for x,y in test],(-L0/2+half,-L0/2+half),*[(Q(4-i)/P,Q(4-i)/P)for i in range(9)]]
    err=max(max(abs(x-u),abs(y-v))for (x,y,t),(u,v)in zip(zz,expect));need(err<tol,'input/two-bank fit')
    return {'measured_inventory':[28,28,2,9],'source_L':'8 + 1/sqrt(2)','nominal_center_errors_less_than':'1e-8'}
def run(f):
    src=source(f)
    # s=(x+y)/sqrt(2), t=(y-x)/sqrt(2) for the [0,W]^2 box.
    a=(W-8)/P-half;r=(W-6)/P
    tLo=-a;tHi=a+1/P
    # Sparse tracks are one unit beyond the other dense track's normal.
    tA=1+tLo;tB=tHi-1
    delta=2*a+P-Q(3)/2
    need(0<delta<Q('.01730015'),'capture window')
    need(r-(1+tA)==delta,'finite left wall capture')
    need(W*P-(1+tA)-(r+6*P)==delta,'finite right wall capture')
    # Both middle tracks also conflict longitudinally with same-side sparse tiles.
    need(abs(tA-tHi)<1 and abs(tB-tLo)<1 and abs(tLo)<half and P+2*delta<2,'slot adjacency')
    s0=half+P;s1=W*P-s0
    need(r+delta-1<1+abs(tHi) and W*P-(1+abs(tHi))<r+6*P-delta+1,'no upper dense beyond upper endpoint sparse')
    slack=s1-s0-8-2*(1-1/P)
    need(Q('.0025')<slack<Q('.0027'),'loose length threshold')
    arms=[];demands=[]
    for i in range(7):
        for j in range(i+1,7):
            # A[0..i],B[i+1/2..j-1/2],A[j..6]; count=8.
            left=cap(s0,r+(Q(i)+half)*P-1+delta)
            mid=cap(r+i*P+1-delta,r+j*P-1+delta)
            right=cap(r+(Q(j)-half)*P+1-delta,s1)
            arms.append([i,j,left,mid,right,left+mid+right])
            # Minimal single halfwidth to attain nine in this already generous relaxation;
            # independent endpoints can both use opposite extrema, not necessarily jointly realizable.
            for l in range(10):
                for m in range(10-l):
                    k=9-l-m;d=[Q(0)]
                    if l:d.append(s0+l-1-(r+(Q(i)+half)*P-1))
                    if m:d.append((Q(m)-1-((j-i)*P-2))/2)
                    if k:d.append(r+(Q(j)-half)*P+1+k-1-s1)
                    demands.append((max(d),i,j,l,m,k))
    best=min(v[0]for v in demands);opts=[list(v[1:])for v in demands if v[0]==best]
    need(best==Q(3)/2-P and best-delta>Q('.06848629'),'material deficit')
    need(len(arms)==21 and max(v[-1]for v in arms)==8,'released cap')
    return dict(source=src,box='8.780',formula_convention='a+b*sqrt(2)',sparse_pitch=str(P),A_start=str(r),dense_track_normals=list(map(str,[tLo,tHi])),sparse_track_normals=list(map(str,[tA,tB])),
                capture_halfwidth=str(delta),loose_two_switch_length_slack=str(slack),
                phase_count_table_i_j_left_middle_right_total=arms,generous_dense_upper=8,
                actual_material_needed={'uprights':51,'sparse':8,'dense':9},scoped_total_upper=67,
                necessary_capture_halfwidth_for_nine_dense=str(best),best_i_j_dense_triplets=opts,
                deficit_to_required_halfwidth=str(best-delta),no_placement_search=True)
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
