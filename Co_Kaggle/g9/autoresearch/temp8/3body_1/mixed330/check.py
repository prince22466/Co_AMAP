"""Reproduce the two-module control and pressure-chain inequalities. No search."""
import csv, hashlib, json, sys
from itertools import combinations
from fractions import Fraction as Q
from pathlib import Path
assert __debug__
# Each field is (a+b/sqrt(2))/2000; exact signs.
def sign(a,b):
    if b<0: return -sign(-a,-b)
    z=a+b if a>=0 else b*b-2*a*a
    return (z>0)-(z<0)
M=2000
U=M//2
h=Q('0.664')
H=int(M*h)
W=18*M+H
def diamond(m,x,y):
    return [(x,M*(i-j),y,M*(i+j+1-m),1) for i in range(m) for j in range(m)]
def bank(origin,length,q,right,top,trim=False):
    L=length*M+H
    def at(i,end):
        return origin*M+(L-i*M-U if end else i*M+U)
    return [(at(i,right),0,at(j,top),0,0) for i in range(q) for j in range(q-i)
            if not (trim and i==q-1 and j==0)]
A=diamond(8,6*M+H//2,6*M+H//2)
B=diamond(3,15*M+U+H//2,16*M+H//2)
for right,top in [(False,False),(False,True),(True,False),(True,True)]:
    A+=bank(0,12,6,right,top)
    B+=bank(13,5,2 if top else 3,right,top,not top and not right)
fill=[]
for i in range(18):
    for j in range(18):
        if max(i,j)<12 or min(i,j)>=13:continue
        lower=i>=12 and j<13
        fill.append((i*M+U+(H if lower else 0),0,j*M+U+(0 if lower else H),0,0))
group=A+B+fill
assert (len(A),len(B),len(fill),len(set(group)))==(148,26,155,329)
assert sum(1-p[-1] for p in group)==256
walls=[sign(x-(0 if z else U),k-(M if z else 0))
       for a,b,v,f,z in group for x,k in [(a,b),(W-a,-b),(v,f),(W-v,-f)]]
assert len(walls)==1316 and min(walls)==0
touch=pairs=0
for (x,b,y,t,z),(u,e,v,f,k) in combinations(group,2):
    levels=[]
    for p,q in ((1,0),(0,1),(1,1),(1,-1)):
        a=p*(x-u)+q*(y-v)
        m=p*(b-e)+q*(t-f)
        if sign(a,m)<0:a,m=-a,-m
        levels.append(sign(a-(2-z-k)*U*(abs(p)+abs(q)),m-(z+k)*M))
    assert max(levels)>=0
    touch+=max(levels)==0
    pairs+=1
assert pairs==53956

# Continuous certificate: all radical bounds rounded outward.
d0,d1=Q('0.70710678'),Q('0.70710679')
assert 2*d0*d0<1<2*d1*d1
R,r=8*d0,3*d0
e,f=5+h-R,Q('1.5')+h-r
assert 11<2*R<16*d1<12 and 4<2*r<6*d1<5
assert (11*11//2,11*4//2,18**2-60-22)==(60,22,242)
assert 64+24==88 and 330-88==242
assert 0<e<Q('.007146') and 0<f<Q('.04268')
assert R-h/2-e>5 and 18+h/2-R+e<13
assert (R+r)/2-h/2-(e+f)/2>Q('3.25')
assert 18+h/2-(R+r)/2+(e+f)/2<Q('14.75')
assert Q('8.25')-Q('.25')==8
assert 2*R-2*e>11 and R+r-e-f>Q('7.5')
assert Q(12)-5==7 and Q('8.5')-Q('1.5')==7
assert Q('8.25')-Q('3.75')<=5 and Q('.25')+Q('2.75')>=0
# Right-of-A lower bound, including x/y and difference bypasses.
assert 5+h<h/2-e+R and h/2+e<1 and 5+h-1<R-e
assert 6>h-2*e and 5+e<R
assert R-e-5>Q('.649')
z=max(5+e-R,Q('1.5')+f-r)
assert 1+h+z<Q('1.086') and z<Q('-.578')
assert max((1+h+2*z)/2,h+z)<Q('.254')
assert 2*h-1<2*h and h-2<h-1
assert 18+h==Q(W,M)
guarded=(18+h)*Q('1.00000001')
report=dict(control={'count':329,'pairs':pairs,'touching':touch,
                     'wall_checks':len(walls),'touching_walls':walls.count(0),
                     'side':str(18+h),'ideal_dilation_side':str(guarded)},
            mixed={'required_uprights':242,'minimum_charges':[60,22],
                   'long_error_ub':str(e),'short_error_ub':str(f),
                   'first_x_offset_lb':str(R-e-5),
                   'last_x_offset_ub':str(max((1+h+2*z)/2,h+z))})
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
    with path.open() as fp:
        sides={row['n']:row['L'] for row in csv.DictReader(fp)
               if row['n'] in ('329','330')}
    gap=Q(sides['330'])-guarded
    assert Q(sides['329'])<18+h and Q('.001301')**2*330<gap*gap<Q('.001303')**2*330 and gap>0
    report.update(s13_spans_sha256=sha,scalar_reference=sides)
print(json.dumps(report,indent=2,sort_keys=True))
