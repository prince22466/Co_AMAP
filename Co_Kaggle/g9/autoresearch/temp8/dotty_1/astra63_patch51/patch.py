"""n51 — one paid exchange of the central upright; two independent geometric bounds."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,sys,csv,json,math,time,collections
ROOT=Path(__file__).resolve().parent
W=HI=F('7.76')
R=F('.35')
TARGET=F('7.685355937288498')
L=F('7.690355937288498')
S=10**14
B=141421356237309
assert B*B<2*S*S<(B+1)**2
# 0 = center measured from low wall, 1 from high. Outer row lengths
# indexed by depth. The last bank's extra bottom and right teeth matter.
PATTERNS={(0,0):(2,1),(1,1):(2,1),(0,1):(4,3,3,1),(1,0):(5,4,4,3,1)}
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
    return [forbid(q)for q in [(0,2.4,-5.5,5.5),(0,5.49,-5.5,-1.74),(0,5.49,1.23,5.5),
        (5.12,5.49,-1.74,-.75),(4.09,5.49,.25,1.23),(0,3.09,.78,1.23)]]

def inventory(narrow):
    global W,HI,R,OB
    W=HI=F('7.68536' if narrow else '7.76')
    R=F('.12' if narrow else '.35')
    OB=[block(*q)for q in CELLS]
    checks=cover()
    if narrow:
        checks+=[forbid(q)for q in [(3.621,5.49,.595,1.23),(4.81,5.49,-1.74,-.84),(4.61,5.26,.08,.25)]]
    lo=F(B,S);hi=F(B+1,S);T=hi*W
    assert T<2*F('5.49')
    assert F('1.74')-F('.75')<1 and F('.25')+F('.75')==1 and F('1.23')-F('.25')<1
    assert F('5.12')-F('2.4')<3 and F('4.09')-F('2.4')<2 and T-2*F('2.4')<7
    # C1 if C full: u in (2.4,3.09); m in [.25,.78). Corner (2,1) forces u>=3/r+.5
    assert (0,0,1,0)in CELLS and (0,0,0,1)in CELLS
    assert F('.25')>1/lo-F('.5') and F('.78')<1/hi+F('.5')
    assert F('2.4')>3/lo-F('.5')
    U0=3/hi+F('.5')
    assert U0>F('2.621') and F('4.09')-1==F('3.09')
    # B1 when seven B. The same relation holds for six at narrow width.
    Lb=6 if narrow else 7
    assert T-F('2.4')-(Lb-1)-U0<1 and F('3.09')-F('2.4')<1
    # Then M_B1<=M_C1-1 < -.22; point (1,2) forces B1.u>=3/r+.5 too.
    assert -F('.75')>-1/hi-F('.5') and -F('.22')<-1/lo+F('.5')
    assert T-F('2.4')-6<U0
    if narrow:
        # Potential total 16 requires 3+3 A, 6 B, 2+2 C.
        # Both ends have B1 and C1 u>=U0. A2, B2, C2 fit in a common strip.
        assert U0+1>F('3.621')
        assert max(F('5.12')-1,T-U0-4,F('4.09'))-F('3.4')<1
        # m_A2 < .595-2 = -1.405. Point (1,w-4) must be avoided on its high-u side.
        assert (0,1,0,3)in CELLS and -F('1.74')>(5-W)/hi-F('.5')
        assert -F('1.405')<(5-W)/lo+F('.5') and F('3.4')>(W-3)/lo-F('.5')
        assert (W-3)/hi+F('1.5')>F('4.81')
        # A3,B3 then |du|<1; B3 must have m>.16, against m<.08 by the cover.
        assert U0+2>F('4.61') and T-U0-3<F('5.26') and F('5.26')-F('4.61')<1
        assert F('1')-F('.84')>F('.08')
        assert F('.11')+W-TARGET<R
    else:
        g=F('1.0096')
        assert (g-1)*180>F('.55')*F(355,113) and g*TARGET<W
        assert F('.30')*g+(g-1)*F('4.5')+W-g*TARGET<R
    best=max(x+y+z+l+r for x in range(4)for y in range(4)for z in range(8)
             for l in range(3)for r in range(3)
             if not(z==7 and (l==2 or r==2))
             and not(narrow and (x,y,z,l,r)==(3,3,6,2,2)))
    assert best==(15 if narrow else 16)
    return dict(test_width=str(W),seat_tolerance=float(R),diamonds_at_most=best,total_at_most=34+best,
           leaves=sum(q['leaves']for q in checks),cover=checks)

def make(wide):
    import numpy as np
    # Two positive controls of the same single relocation. Never combine their counts.
    w=7.69037 if wide else float(TARGET)-.000002
    left=([[2.43790,-1.402369],[3.437902,-1.402369],[4.621328,-1.01185],
           [2.621322,-.402368],[3.621324,-.402368],[4.621330,-.011846],[2.621322,.597634],[3.621324,.597634]]
           if wide else [[2.44,-1.390],[4.00,-1.510],[2.625,-.382],[3.628,-.434],
                          [4.631,-.434],[2.625,.624],[3.628,.572]])
    left=np.array(left)
    U,M=np.r_[left,left*[-1,1]+[w*math.sqrt(2),0]].T
    seats=[]
    for a,b,i,j in CELLS:
        x=.50000002+1.000000015*i;y=.50000002+1.000000015*j
        seats.append((w-x if a else x,w-y if b else y,0.))
    return np.r_[np.array(seats),np.c_[(U+M)/math.sqrt(2),(U-M)/math.sqrt(2),np.full(len(U),np.pi/4)]],w
def witness(d,replay,wide):
    import numpy as np
    from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact
    t,w=make(wide);n=len(t)
    if not replay:
        r=exact(t,w,d,'patch');assert r['center_expansion']==0
    f=d/f'patch_{n}.csv'
    with f.open()as fp:raw=[tuple(r[k]for k in ('x','y','angle'))for r in csv.DictReader(fp)]
    assert len(raw)==n
    result=routes(n,raw)
    assert all(v['side'] and ((TARGET<F(v['side'])<F('7.76')) if wide else F(v['side'])<TARGET)for v in result.values())
    q=np.asarray(raw,float);q[:,:2]+=w/2
    assert np.max(abs(t-q))<1e-12
    u=np.stack((np.cos(q[:,2]),np.sin(q[:,2])),axis=1)
    axes=np.stack((u,u[:,::-1]*[-1,1]),axis=1)
    pts=q[:,None,:2]+.5*np.array([[-1,-1],[-1,1],[1,1],[1,-1]])@axes
    i,j=np.triu_indices(n,1)
    A=np.concatenate((axes[i],axes[j]),axis=1).transpose(0,2,1)
    v=pts[i]@A;b=pts[j]@A
    sep=np.maximum(v.min(1)-b.max(1),b.min(1)-v.max(1)).max(1)
    wall=min(pts.min(),w-pts.max())
    assert wall>1e-8 and sep.min()>1e-8
    return dict(routes=result,sha=hashlib.sha256(f.read_bytes()).hexdigest(),actual_count=n,
       minimum_gap=float(sep.min()),any_diamond_gap=float(sep[j>=34].min()),
       wall=float(wall),pair_count=len(i),at_material_gate=not wide)
def main(d,verify):
    from ..astra63_cap51.capacity import baseline
    _,src=baseline()
    old=dict(src['exact_uprights'])
    assert old[28]==(1,0,3,3)
    assert set(old.values())-set(CELLS)=={old[28]} and set(CELLS)-set(old.values())=={(0,1,2,2)}
    if not verify:d.mkdir(parents=True,exist_ok=True)
    obj=dict(sha=src['sha'],change=[old[28],(0,1,2,2)],broad=inventory(False),narrow=inventory(True),score_offer=False)
    f=d/'receipt.json'
    if verify:
        prev=json.loads(f.read_text())
        assert all(prev[k]==json.loads(json.dumps(v))for k,v in obj.items())
    print([(obj[k]['total_at_most'],obj[k]['leaves'])for k in ('broad','narrow')])
    if '--certificate-only'not in sys.argv:
        obj['physical']=[witness(d,verify,q)for q in (True,False)]
        if verify:
            for a,b in zip(prev['physical'],obj['physical']):assert a['sha']==b['sha'] and a['routes']==b['routes']
        else:f.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
        print(obj['physical'])
    print('CPU',time.process_time())
if __name__=='__main__':main(Path(sys.argv[1]),'--verify'in sys.argv)

