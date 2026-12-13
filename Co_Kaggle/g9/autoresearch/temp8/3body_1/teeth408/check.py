"""Two exact mathematical endpoints; no pose inputs. Standard library only."""
import csv, hashlib, json, sys
from pathlib import Path
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import combinations

if not __debug__:
    raise RuntimeError("Enable assertions")

# Pairs (a,b) denote a+b/sqrt(2). Coordinates and supports doubled.
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def sign(x):
    a,b=x
    if a<0: return -sign((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if sign(x)>=0 else (-x[0],-x[1])

W=(40,2)
upri=((1,0),(2,0))
diam=((0,2),(0,2))

def bank(k,ne):
    for i in range(k):
        for j in range(k-i):
            x,y=(2*i+1,0),(2*j+1,0)
            if ne: x,y=sub(W,x),sub(W,y)
            yield (x,y,upri)

def controls(r):
    # r=0 restores NE rank; r=1 restores SW rank.
    fixed=set(bank(19,False)) | set(bank(18,True))
    full=set(bank(19+r,False)) | set(bank(19-r,True))
    assert fixed<=full and len(fixed)==361 and len(full-fixed)==19+r
    caps=[((39,2),(1+2*r,0),upri),((1+2*r,0),(39,2),upri)]
    row=[((20+r,1+j),(20+r,1-j),diam) for j in range(-25+r,26-r,2)]
    w=sorted(full)+caps+row
    assert len(set(w))==len(w)==408 and len(w)-len(fixed)==47
    walls=0
    contacts=0
    pairs=0
    for x,y,(a,_) in w:
        for t in (x,y,sub(W,x),sub(W,y)):
            v=sign(sub(t,a))
            assert v>=0
            walls+=int(v==0)
    for (x,y,(a,b)),(X,Y,(A,B)) in combinations(w,2):
        pairs+=1
        u,v=sub(x,X),sub(y,Y)
        l,m=add(a,A),add(b,B)
        g=max(sign(sub(mag(diff),s))
              for diff,s in ((u,l),(v,l),(add(u,v),m),(sub(u,v),m)))
        # Every tested direction is a valid necessary projection for overlap;
        # the union of actual two edge-normal pairs is included.
        assert g>=0
        contacts+=int(g==0)
    assert pairs==83028
    return dict(SW=19+r,NE=19-r,fixed=len(fixed),restored=len(full-fixed),
                end_caps=len(caps),diamonds=len(row),pairs=pairs,
                contacts=contacts,wall_contacts=walls)

def gate(r):
    Wt=F('20.680')
    delta=Wt-20
    # H=sqrt(2)*delta; H<1. Hence H+sqrt(2)-2 < sqrt(2)-1 <1.
    assert 2*delta**2<1 and 2<2**2
    # |x-y|=m; aligned teeth at m,m-2,...,-m.
    m=18-r
    def tips(t): return set(range(1-t,t,2))
    assert tips(19+r)&tips(19-r)==set(range(-m,m+1,2))
    area=(Wt-m)**2/2
    sw=ne=0
    if r:
        # x-y>=17: SW base row 0<=y<=1 has width 20-(17+y);
        # NE last cell x>=Wt-1, y>=Wt-18 contributes a half-cell.
        assert 20<=Wt and Wt-18>1 and 18-m==1
        sw=F(20-m)-F(1,2)
        ne=F(1,2)
    left=area-sw-ne
    assert 3<=left<4
    cap=m+2*int(left)
    assert cap==24-r and cap<26-r
    return dict(paired_tips=m+1,interior_gaps=m,end_area=str(area),
                omitted_host_subtraction=r==0,charged_SW=str(sw),charged_NE=str(ne),
                remaining_area_bound=str(left),diamonds_at_most=cap,needed=26-r)

sha="241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
sides={407:'20.691456507375175',408:'20.707106781186596',
       448:'21.685977301736173',449:'21.707106781186610',
       492:'22.692566221479762',537:'23.687041564792597'}
price=D("20.680001")
winners=[(407,0),(408,0),(448,1),(449,1),(492,2),(537,3)]
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    with path.open() as f:
        vals={int(r["n"]):r["L"] for r in csv.DictReader(f)}
    assert all(vals[n]==v for n,v in sides.items())
    assert winners==[(n,k-20) for k in range(20,32)
               for n in range(k*k+1,min(k*k+8,1000)+1)
               if D(vals[n])>price+(k-20)]
with localcontext() as ctx:
    ctx.prec=32
    gain=sum((D(sides[n])-(price+j))/D(n).sqrt() for n,j in winners)
print(json.dumps(dict(width="20+1/sqrt(2)",size=408,
                 controls=[controls(i) for i in (0,1)],
                 target_width="20.680",axis_only=[gate(i) for i in (0,1)],
                 scalar_sha256=sha,scalar_spans=sides,
                 guarded_width_only=str(price),guarded_gain_only=str(gain)),
                 indent=2,sort_keys=True))
