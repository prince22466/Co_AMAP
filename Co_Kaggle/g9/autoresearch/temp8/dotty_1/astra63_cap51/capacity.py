"""n51 — continuous occupancy limits for unlabeled diamonds in four moving corner banks."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,sys,csv,json,math,time,collections
ROOT=Path(__file__).resolve().parent
W=F('7.69035593728849')
HI=F('7.69035593728850')
assert (3*W-16)**2<50<(3*HI-16)**2
R=F('.31')
TARGET=F('7.685355937288498')
L=F('7.690355937288498')
S=10**14
B=141421356237309
assert B*B<2*S*S<(B+1)**2
# 0 = center measured from low wall, 1 from high. Outer row lengths
# indexed by depth. The last bank's extra bottom and right teeth matter.
PATTERNS={(0,0):(2,1),(1,1):(2,1),(0,1):(4,3,2,1),(1,0):(5,4,4,4,1)}
CELLS=[(a,b,i,j) for (a,b),rows in PATTERNS.items()for j,w in enumerate(rows)for i in range(w)]
assert len(CELLS)==34
assert all((1-b,1-a,j,i)in CELLS for a,b,i,j in CELLS)
assert all(i==0 or (a,b,i-1,j)in CELLS for a,b,i,j in CELLS)
assert all(j==0 or (a,b,i,j-1)in CELLS for a,b,i,j in CELLS)
def occ(k,i):return (W-1-i,W-i-R)if k else (i+R,i+1)
def block(a,b,i,j):
    x,X=occ(a,i);y,Y=occ(b,j)
    def inward(A,C):
        return math.ceil(A)+40,math.floor(C)-40
    return (inward(B*x-S,B*X+S),inward(B*y-S,B*Y+S),
          inward((B*(x+y)-S)/2,(B*(X+Y)+S)/2),
          inward((B*(x-Y)-S)/2,(B*(X-y)+S)/2))
OB=[block(*q)for q in CELLS]
def blocked(box):
    u,U,m,M=box
    if U+M<S or U-m<S or u+m>HI*(B+1)-S or u-M>HI*(B+1)-S:return -1
    for j,((l,r),(p,q),(d,e),(f,g))in enumerate(OB):
        if (d<=u and U<=e and f<=m and M<=g and l<=u+m and U+M<=r and p<=u-M and U-m<=q):return j
    return None
def forbid(t):
    tally=collections.Counter()
    def rec(b,i):
        k=blocked(b)
        if k is not None:tally[k]+=1;return
        assert i<60 and sum(tally.values())<20000,('open',t,[float(z/S)for z in b],i)
        u,U,m,M=b
        if U-u>M-m:
            z=(u+U)//2;rec((u,z,m,M),i+1);rec((z,U,m,M),i+1)
        else:
            z=(m+M)//2;rec((u,U,m,z),i+1);rec((u,U,z,M),i+1)
    rec(tuple(round(S*F(str(z)))for z in t),0)
    return dict(zone=t,leaves=sum(tally.values()),support={str(k):v for k,v in sorted(tally.items())})
def cover():
    return [forbid(q)for q in [(0,2.4,-5.5,5.5),(0,5.44,-5.5,-1.6099),(0,5.44,1.20,5.5),
        (4.86,5.44,-.61,1.20),(3.86,5.44,.39,1.20),(0,2.86,.77,1.20),(4.61,5.44,-.30,.39)]]

def count():
    # rlo < sqrt(2) < rhi. Fractions below, not binary approximations.
    rlo=F(B,S);rhi=F(B+1,S)
    assert HI*rhi/2<F('5.44') and HI*rhi<F('10.88')
    # Three bands are each narrower than one (half-open at +.39).
    assert F('1.6099')-F('.61')<1 and F('.39')+F('.61')==1 and F('1.2')-F('.39')<1
    assert HI*rhi-2*F('2.4')<7 and F('4.86')-F('2.4')<3 and F('3.86')-F('2.4')<2
    # In a full B+C side, the two first centers are both in (2.4,2.86).
    assert F('4.86')-2==F('3.86')-1==F('2.86') and F('2.86')-F('2.4')<1
    assert F('.77')-1==-F('.23')
    # Corner (1,2) projects to (3/r,-1/r), forcing B1.u>=3/r+.5.
    assert -F('.61')>-1/rhi-F('.5') and -F('.23')<-1/rlo+F('.5')
    assert F('2.4')>3/rlo-F('.5')
    assert 3/rhi+F('2.5')>F('4.61')
    # B3.x <= W-4-1/r because the left edge of (1,0,3,3) is present.
    assert (F('4.61')+F('.30'))/rhi>3+R and (F('4.86')+F('.61'))/rlo<4
    assert (F('4.86')-F('.30'))/rlo<W-4-R
    assert (1,0,3,3)in CELLS and (0,0,0,1)in CELLS and (0,1,1,2)in CELLS
    # M_B3 - [(5-W)/r+1.5] <= (3W-16)/r -5 < 0.
    assert 3*W>16 and (3*W-16)**2<50<(3*HI-16)**2
    # General w in [W,(16+5*sqrt(2))/3) has (3*w-16)^2 < 50 by definition.
    assert R>=F('.30')+HI-TARGET
    # A3 vs B3: if low belt count n>=6 then their u distance is <1.
    assert F('4.86')-F('4.4')<1 and HI*rhi-F('5.4')-F('4.61')<1
    # Corner (2,W-3) forces A3.u >= (W-1)/r+.5.
    assert -F('1.6099')>(5-W)/rhi-F('.5')
    assert F('4.4')>(HI-1)/rlo-F('.5')
    p0=(W-1)/rhi+F('.5')
    assert p0>F('5.23')
    assert HI*rhi-F('6.4')<p0 and HI*rhi-2*p0<1
    # Arithmetic inventory across both mirror halves.
    winners=[];best=-1
    for A in range(8):
        for left in range(6):
            for right in range(6):
                if A==7 and 5 in (left,right):continue
                if A==6 and left==right==5:continue
                if A+left+right>best:winners=[];best=A+left+right
                if A+left+right==best:winners.append((A,left,right))
    assert best==15
    # A measured angular tube at the material gate.
    gain=F('1.00065')
    assert (gain-1)*180>F('.037')*F(355,113) and gain*TARGET<W
    assert F('.30')*gain+(gain-1)*F('4.5')+HI-gain*TARGET<R
    return dict(bound=best,total=34+best,possible_ceiling_inventories=winners,
       u3min=float(p0),critical='(16+5*sqrt(2))/3',
       inner_scale=float(gain),scaled_material_side=float(gain*TARGET))

def pos(bank,w):
    a,b,i,j=bank
    return (w-i-F('.5')if a else i+F('.5'),w-j-F('.5')if b else j+F('.5'))
def baseline():
    path=ROOT.parents[1]/'submission_13.csv'
    if not path.is_file():path=ROOT.parents[3]/'submissions'/'submission_13.csv'
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
    rows=[]
    for r in csv.DictReader(path.open()):
        if r['n']=='51':
            assert int(r['square_id'])==len(rows)
            rows.append(tuple(r[k]for k in ('x','y','angle')))
        if len(rows)==51:break
    assert len(rows)==51
    cells=[];diamonds=[]
    for i,(x,y,z)in enumerate(rows):
        if F(z)==0:
            hits=[]
            for c in CELLS:
                X,Y=pos(c,L)
                if max(abs(X-F(x)-L/2),abs(Y-F(y)-L/2))<F('1e-12'):hits.append(c)
            assert len(hits)==1;cells.append((i,hits[0]))
        else:
            assert abs(abs(float(z))-math.pi/4)<1e-12,(i,z)
            diamonds.append(i)
    assert len(diamonds)==17 and sorted(q[1]for q in cells)==sorted(CELLS)
    return rows,dict(sha=sha,exact_uprights=cells,diamonds=diamonds)
def build():
    import numpy as np
    w=float(TARGET)-.000002
    # 34 seats, deliberately tiny interior padding on both wall and pitch.
    T=[]
    for a,b,i,j in CELLS:
        x=.5000002+1.00000015*i;y=.5000002+1.00000015*j
        T.append([w-x if a else x,w-y if b else y,0.])
    # Three alternative free-center lanes. Low belt: 2+1+2, not S13's 7.
    left=np.array([[2.44,-1.390],[4.00,-1.510],[2.625,-.382],[3.628,-.434],
       [4.631,-.434],[2.625,.624],[3.628,.572]])
    c=w/math.sqrt(2)
    U,M=np.r_[left,[[c,-1.51]],left*[-1,1]+[2*c,0]].T
    Q=np.c_[(U+M)/math.sqrt(2),(U-M)/math.sqrt(2),np.full(len(U),np.pi/4)]
    return np.r_[np.array(T),Q],w
def witness(d,replay,srcrows):
    import numpy as np
    from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact
    ref=routes(51,srcrows)
    assert all(v['side'] and abs(float(v['side'])-float(L))<1e-13 for v in ref.values())
    t,w=build()
    if not replay:
        r=exact(t,w,d,'belt');assert r['center_expansion']==0
    f=d/'belt_49.csv'
    with f.open()as fp:raw=[tuple(r[k]for k in ('x','y','angle'))for r in csv.DictReader(fp)]
    assert len(raw)==49
    R0=routes(49,raw)
    assert all(v['side'] and F(v['side'])<TARGET for v in R0.values())
    q=np.asarray(raw,float);q[:,:2]+=w/2
    assert np.max(abs(t-q))<1e-12
    # Independently project all 1,176 pairs of actual unit polygons.
    u=np.stack((np.cos(q[:,2]),np.sin(q[:,2])),axis=1)
    axes=np.stack((u,u[:,::-1]*[-1,1]),axis=1)
    pts=q[:,None,:2]+.5*np.array([[-1,-1],[-1,1],[1,1],[1,-1]])@axes
    i,j=np.triu_indices(49,1)
    A=np.concatenate((axes[i],axes[j]),axis=1).transpose(0,2,1)
    v=pts[i]@A;b=pts[j]@A
    sep=np.maximum(v.min(1)-b.max(1),b.min(1)-v.max(1)).max(1)
    wall=min(pts.min(),w-pts.max())
    assert wall>1e-7 and sep.min()>1e-7
    return dict(admitted=ref,control=R0,sha=hashlib.sha256(f.read_bytes()).hexdigest(),actual_count=49,
       inventory=[5,5,5],minimum_gap=float(sep.min()),any_diamond_gap=float(sep[j>=34].min()),
       wall=float(wall),pair_count=len(i))
def main(d,verify):
    if not verify:d.mkdir(parents=True,exist_ok=True)
    records=cover();bound=count()
    rows,src=baseline()
    proofs=dict(nominal=str(L),material=str(TARGET),critical_lower=str(W),critical_upper=str(HI),occupation_inset=str(R),seat_radius='0.30',
               source=src,cover=records,leaves=sum(q['leaves']for q in records),arithmetic=bound)
    f=d/'receipt.json'
    if verify:
        old=json.loads(f.read_text());assert old['proof']==json.loads(json.dumps(proofs))
    if '--certificate-only'not in sys.argv:
        hit=witness(d,verify,rows)
        if verify:assert hit['sha']==old['witness']['sha'] and hit['control']==old['witness']['control']
        else:f.write_text(json.dumps(dict(proof=proofs,witness=hit,score_offer=False),indent=2)+'\n')
        print(hit)
    print(bound,'cover',proofs['leaves'],'CPU',time.process_time())
if __name__=='__main__':main(Path(sys.argv[1]),'--verify'in sys.argv)

