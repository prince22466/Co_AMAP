"""Static rational audit of four double-ended controls and the two-line charge."""
from fractions import Fraction as Q
import hashlib, csv, sys, json
from pathlib import Path
from itertools import combinations

assert __debug__
W, c, s, h = Q(87,8), Q(165,173), Q(52,173), Q(1,2)
assert c*c+s*s==1 and 0<s<c
P=c+s
a=Q(23,8)
D=(P*W-8)/2
I=((Q(1),Q(0)),(Q(0),Q(1)))
F=((c,-s),(s,c))

def dot(u,v):
    return u[0]*v[0]+u[1]*v[1]

def rad(A,e):
    return sum(abs(dot(n,e)) for n in A)/2

def bar(t,v):
    return [(s*(t+h)+c*(v+j+h),c*(t+h)-s*(v+j+h),F)
            for j in range(3)]

def flip(tiles):
    return [(W-x,W-y,B) for x,y,B in tiles]

def verify(tiles):
    assert len(tiles)==len(set(tiles))==106
    wall=[d-rad(B,e) for x,y,B in tiles
          for d,e in [(x,I[0]),(W-x,I[0]),(y,I[1]),(W-y,I[1])]]
    g=[max(abs(dot((x-X,y-Y),e))-rad(B,e)-rad(A,e) for e in A+B)
       for (x,y,B),(X,Y,A) in combinations(tiles,2)]
    assert min(g)==min(wall)==0 and len(g)==5565 and len(wall)==424
    return dict(pairs=len(g),pairs_touching=g.count(0),
                walls=len(wall),walls_touching=wall.count(0),
                positive_pair_min=str(min(t for t in g if t)))

nw=[(i+h,W-j-h,I) for i in range(8) for j in range(8-i)]
core=nw+flip(nw)
for j,i in enumerate((0,1,2,3,3,4,5,6)):
    core+=bar(D+j,c*(1+i)-s*(a+i))
assert len(core)==96
row=[(i+h,h,I) for i in range(2)]
ends={'upright':row+[(i+h,1+h,I) for i in range(3)],
      'oblique':row+bar(c*(1+3*s),-s*(1+3*s))}
assert all(s*x+c*y+rad(B,(s,c))<=D for L in ends.values() for x,y,B in L)
audit={k+'-'+j:verify(core+L+flip(R))
       for k,L in ends.items() for j,R in ends.items()}

# Two horizontal lines. Any tilted unit has a top vertex at x>=s.
Y=(D-s*s)/c
A=c
B=Y-c
G=min(1/c,(P-(B-A))/(s*c))
assert 0<A<1 and A<B and 0<B-A<1
assert P<=Y and B>1 and (D-s)/c-B<1 and Y-B==c
assert 0<A-P/2 and 0<B-A and G>Q('1.0443')
assert Q(3)<(D-c*B)/s<4 and 2<a<3

# Rightmost x at y=B: all positions are center positions when upper case.
M=(a*c-s+s*B)/c
M0=max(a,(D-h*P-c*(1+h))/s+h)
d=(c*c-s*s+2*c*s)/2
assert c*c>s*s
M1=(D-d-c*(1+h*P))/s+h*P
X=(D-d+s*a-c-h)/(2*s)
Z=(D-d-s*a+c+h)/(2*c)
M2=(c*X+s*Z+h-s*B)/c
assert max(a,M0,M1,M2)<=M
assert a+M<5+G
# Exception: negative bearing and lower face height >=1.
J=(D-c*(1+c))/s+(s/c)*(B-1-c)
assert 1+h*P>=B-(c-s)/2 and Y-h*P<=B+(c-s)/2
assert J>=M and a+J<5+1/c
assert a*c+s*(a-2)>3
# Distinct first pencil calculation only: (24,7)/25
c0,s0=Q(24,25),Q(7,25)
width0=W*(c0+s0)-6*c0*s0
assert c0*c0+s0*s0==1 and c0*a+s0*(a-2)>3 and width0<12
checks=dict(line_y1=A,line_y2=B,tilted_charge=G,ordinary_limit=a+M,
            bypass_limit=a+J,bypass_charge=1/c,upright_max_x=M0,
            positive_ymin_max_x=M1,positive_face_max_x=M2,
            negative_face_max_x=M,negative_ymin_max_x=J,
            preliminary_bar_span=width0,terminal_limit=D)
out=dict(controls=audit,exact={k:str(v) for k,v in checks.items()},
         display={k:float(v) for k,v in checks.items()},count=106,width=str(W))
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    with path.open() as fp:
        sides={r['n']:r['L'] for r in csv.DictReader(fp)
               if r['n'] in ('106','107','108')}
    assert Q(sides['106'])<Q(sides['107'])<W<Q(sides['108'])
    out.update(s13_spans_sha256=sha,scalar_reference=sides)
print(json.dumps(out,indent=2,sort_keys=True))
