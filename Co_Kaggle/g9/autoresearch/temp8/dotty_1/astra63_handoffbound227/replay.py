"""n227: crossed wall-post release and material transfer. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def locate(p):
    p=str(p)
    if p=='submission_13.csv':return Path('submissions')/p
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(p):return hashlib.sha256(locate(p).read_bytes()).hexdigest()
pins={
    'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',

}
assert all(sha(k)==v for k,v in pins.items())
from autoresearch.common.score_official import verify
import io,pandas as pd
def audit(q):
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(q);text=f.getvalue()
    r={'decimal':q,'python_float_repr':[tuple(repr(float(a))for a in x)for x in q]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        tab=pd.read_csv(io.StringIO(text),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(tab))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((len(q),rows))
        assert n==len(q)
        cert[key]=dict(side=loc,why=why)
    return cert

def distance(A,B):
    x,y,a=A;u,v,b=B
    c,s=cs(a);e,f=cs(b);X=x-u;Y=y-v
    P=[abs(X*c+Y*s),abs(X*s-Y*c),abs(X*e+Y*f),abs(X*f-Y*e)]
    R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
    return max(a.l for a in P)-R.h,max(a.h for a in P)-R.l

def physical(rows,w):
    n=len(rows)
    A=[tuple(map(rat,t))for t in rows]
    gap=10*K
    for i,t in enumerate(A):
        for j in range(i):gap=min(gap,distance(t,A[j])[0])
    wall=min((pt(w)/2-H(a)-abs(t)).l for x,y,a in A for t in [x,y])
    assert min(gap,wall)>0,(gap,wall)
    v=audit(rows)
    assert all(r['side'] and r['why']=='ok' and F(r['side'])<F(w) for r in v.values())
    return dict(n=n,pairs=n*(n-1)//2,wall_min=wall,gap_min=gap,v20=v)

import math,collections,resource,time,itertools



import functools
n=227
with open('submissions/submission_13.csv') as f:
    source=[tuple(r[h] for h in ('x','y','angle')) for r in csv.DictReader(f) if r['n']==str(n)]
assert len(source)==n
rows=[tuple(map(rat,t)) for t in source]
p=[r[:2]for r in rows]
T=pt('15.558626')  # strict outward rounding
z=pt('.9999')
assert sm(z*pt('1.0001'),1)
def sqrtrange(v):
    assert v.l>=0
    return I(math.isqrt(v.l*K),math.isqrt(v.h*K)+1)
def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def diff(a,b):return (a[0]-b[0],a[1]-b[1])
def loc(i,d):
    w=pt(d)
    return tuple(v+I(-w.h,w.h)for v in p[i])
def off(t):return (-t[1],t[0])
def value(x):return [x.l,x.h]
def direction(v):
    L=sqrtrange(dot(v,v))
    return L,(v[0]/L,v[1]/L)

# For |transverse error|<=.207 the chord in ANY orientation is at least 1.
assert 2*707**2 < 1000**2
assert sm(pt('.18')+pt('.02')+pt('.000001'),'.207')
SWING='-.591250669190036'
# Order along the probe is NW to SE.
bridges=[
 [88,187,177,167,157],
 [198,188,178,168,159],
 [199,189,179,180,170],
 [201,191,181,171,161],
 [202,192,182,172,163],
 [203,204,194,184,174],
 [205,195,185,175,165],
 [206,196,186,176,52]]
def path(i,k,s):
    # Discover an aligned unit wall rail, prove its population/order.
    out=[i]
    for step in range(1,20):
        target=p[i][k]+step*s
        if big(abs(target),'7.8'):break
        js=[j for j in range(n)if sm(abs(p[j][k]-target),'.000001') and sm(abs(p[j][1-k]-p[i][1-k]),'.000001')]
        assert len(js)==1
        out+=js
    assert big(p[out[-1]][k]*s,'7.28')
    assert all(F(source[i][2])==0 for i in out)
    assert all(big(s*(p[j][k]-p[i][k]),'.99999') for i,j in zip(out,out[1:]))
    return out

def supports(ch):
    lhs,rhs=ch[0],ch[-1]
    a,b,c,d=path(lhs,0,-1),path(lhs,1,1),path(rhs,0,1),path(rhs,1,-1)
    assert len(a)+len(c)==13 and len(b)+len(d)==14
    # The facing virtual NW and SE corners. Each rail post except the
    # endpoint contributes a chord of length >=1, the endpoint contributes z.
    P=(-T/2+len(a)-1+z,T/2-len(b)+1-z)
    Q=(T/2-len(c)+1-z,-T/2+len(d)-1+z)
    assert big(P[0]-loc(lhs,'.02')[0],0) and sm(P[1]-loc(lhs,'.02')[1],0)
    assert big(Q[1]-loc(rhs,'.02')[1],0) and sm(Q[0]-loc(rhs,'.02')[0],0)
    return (P,Q),[a,b,c,d]

def arm(ch,r,broad=False,theta204=None):
    (P,Q),rails=supports(ch)
    L,E=direction(diff(Q,P))
    G=off(E)
    assert sm(L,3)
    out=dict(bridge=ch,rails=rails,span=value(L))
    ii=ch[1:-1]
    assert all(F(source[i][2])==F(SWING) for i in ii)
    if r in [2,7]:
        # Three unrestricted spins between the virtual corners.
        H=[diff(loc(i,'.05'),P)for i in ii]
        assert all(big(dot(D,E),0) and sm(dot(D,E),L) for D in H)
        offset=max(abs(dot(D,G)).h for D in H)
        assert offset<pt('.207').l
        return out|dict(method='free chord',max_offset=offset,excess=3*K-L.h)
    boxes={}; ex={}; ey={}; s={}; c={}; m={}; t={}
    for i in ii:
        xy,dt=('.005','.003') if i==204 and not broad else ('.01','.01')
        boxes[i]=loc(i,xy)
        da=pt(dt).h
        ex[i]=cs(rows[i][2]+(theta204 if i==204 and theta204 is not None else I(-da,da)));ey[i]=off(ex[i])
        s[i]=dot(ex[i],G)
        assert big(s[i],'-.060') and sm(s[i],0)
        c[i]=sqrtrange(1-s[i]*s[i]);assert big(dot(ex[i],E),0)
        m[i]=s[i]/c[i]
        t[i]=dot(diff(boxes[i],P),G)
    # Opposite-normal and f-face switches are checked; e faces for both
    # bodies are admitted, even if a particular one cannot really carry.
    losses=[]
    for i,j in zip(ii,ii[1:]):
        D=diff(boxes[j],boxes[i])
        for h in (i,j):
            assert sm(abs(dot(D,ey[h])),1) and big(dot(D,ex[h]),0)
        # Internal e_i contact: surplus = |m_i-m_j| c_j/2
        #                + (m_i-m_j)*(s_j/2 - t_j).
        # e_j contact instead: c_i/2 and (-s_i/2 - t_i).
        C=max(0,(abs(s[j]/2-t[j])-c[j]/2).h,(abs(s[i]/2+t[i])-c[i]/2).h)
        losses.append((I(C)*abs(m[i]-m[j])).h)
    ends=[]
    for i,j,A,sign in [(ii[0],ch[0],P,1),(ii[-1],ch[-1],Q,-1)]:
        U=tuple(sign*v for v in diff(boxes[i],loc(j,'.02')))
        V=tuple(sign*v for v in diff(boxes[i],A))
        co,si=ex[i][0],-ex[i][1]
        assert big(co,0) and big(si,0)
        assert sm(abs(dot(U,ey[i])),(1+z*(co+si))/2)
        assert big(dot(U,ex[i]),0)
        # Axis insquare of side z versus the end blade. The end corner
        # can only move inward from A. x,y axis alternatives are charged.
        bound=(co+si+z)/2
        assert sm(-U[0],bound) and sm(U[1],bound)
        candidates={'e':0}
        if not sm(U[0],bound):
            candidates['x']=(si*(V[1]-(co-si)/2)/c[i]).h
        if not sm(-U[1],bound):
            candidates['y']=(co*((co-si)/2-V[0])/c[i]).h
        ends.append(candidates)
    slack=sum((1/c[i]).l for i in ii)-L.h-sum(losses)
    final=slack-sum(max(j.values())for j in ends)
    if broad:
        assert r==6 and slack>0 and max(ends[1].values())==0
        # If this arm survived by switching the end axis, it would need
        # the end face x-post to land beyond BOTH coordinate lower bounds.
        i=ii[0];co,si=ex[i][0],-ex[i][1]
        xjump=(P[0]+(co+si)/2-p[i][0]).l
        yjump=(P[1]+(co-si)/2+I(slack)*c[i]/si-p[i][1]).l
        out['necessary_if_escaping']=dict(face='203 x',dx204=xjump,dy204=yjump)
    else:assert final>0,(ch,slack,losses,ends,final)
    return out|dict(method='signed',joints=losses,ends=ends,slack_before_end_charge=slack,excess=final)
results=[arm(ch,i+1)for i,ch in enumerate(bridges)]
alt=arm(bridges[5],6,True)

slices=[]
for t in range(64):
    da=K//3200
    dz=I((t-32)*da,(t-31)*da)
    proof=arm(bridges[5],6,True,dz)
    if proof['excess']<=0:
        q=proof['necessary_if_escaping']
        slices.append((t,q['dx204'],q['dy204']))

assert len(slices)==39
bounds=dict(dx=min(x for _,x,y in slices),dy=min(y for _,x,y in slices),
            five_dx_plus_dy=min(5*x+y for _,x,y in slices),
            max_angle_change=(max(i for i,x,y in slices)-31)*(K//3200))
assert bounds['dx']>pt('.00237').h and bounds['dy']>pt('.00241').h
assert bounds['five_dx_plus_dy']>pt('.0217').h
alt.update(escaping_angle_buckets=slices,necessary_over_remaining_buckets=bounds)

# The 8 supports form a K8 with two crossing choices per edge.
families=[set(sum(r['rails'],[])+r['bridge']) for r in results]
inc={i:tuple(j+1 for j,t in enumerate(families) if i in t)for i in range(n)}
types=collections.defaultdict(list)
for i,e in inc.items():types[e].append(i)
assert all(len(f)==28 for f in families)
assert len(types[()])==59 and max(map(len,inc.values()))==2
edges=list(itertools.combinations(range(1,9),2))
assert all(len(types[e])==2 for e in edges)
def side(i):return 1 if big(p[i][0],p[i][1]) else -1
assert all(sorted(map(side,types[e]))==[-1,1]for e in edges)
def match(slots):
    if not slots:
        yield ();return
    i=slots[0]
    for j in slots[1:]:
        for e in match([x for x in slots if x not in [i,j]]):
            for h in types[i,j]:
                yield (h,*e)
quads=list(match(list(range(1,9))))
assert len(quads)==len(set(quads))==105*16
centers=[i for i in range(n)if len(inc[i])==2]
# Every crossing has all four cardinal neighbors delivered by its two rails.
for i in centers:
    for axis,sign in itertools.product((0,1),(-1,1)):
        j=path(i,axis,sign)[1] if sign==(side(i)*(1-2*axis)) else next(
            j for j in range(n)if sm(abs(p[j][axis]-p[i][axis]-sign),'.000001')
                and sm(abs(p[j][1-axis]-p[i][1-axis]),'.000001'))
        assert set(inc[i])&set(inc[j])
        assert sm(abs(p[j][axis]-p[i][axis]-sign),'.000001') and sm(abs(p[j][1-axis]-p[i][1-axis]),'.000001')
# All other roles in these rails within .08 in both components:
# at every radius in [.18,1.23] at least one of the four adjacent disks
# overlaps. The quadratic attains its maximum at an endpoint.
assert 1414**2<2*10**6<1415**2
for r in map(pt,('.18','1.23')):
    sq=1+r*r-pt('1.414')*r
    assert sm(sqrtrange(sq)+pt('1.415')*pt('.080001'),1)

# Crossed-ray counterfactual. Each selected brace and outward ray is charged
# explicitly and simultaneously. Sign choices treated by Cartesian pairwise
# testing; a rejection needs a real clash independent of either sign.
xy=F('.004975')
lam=F('1.000051')
@functools.lru_cache(None)
def ray(i):
    s=side(i)
    return (path(i,0,s)[1:],path(i,1,-s)[1:])
def moves(C):
    m=[[0,0,False]for _ in range(n)]
    for i in C:
        s=side(i)
        assert not any(m[i])
        m[i]=[s,-s,True]
        for k,r in enumerate(ray(i)):
            for j in r:
                assert not m[j][2] and not m[j][k]
                m[j][k]=s*(2-4*k)
    return [tuple(x)for x in m]
wctrl='15.585'
@functools.lru_cache(None)
def options(i,u):
    x,y,a=source[i]
    choices=[]
    for t in (['.01','-.01'] if u[2] else [a]):
        xyout=tuple(repr(float((F(v)+xy*du)*lam))for v,du in zip((x,y),u))
        z=(*xyout,t)
        A=tuple(map(rat,z))
        assert all(sm(abs(q)+H(A[2]),pt(wctrl)/2)for q in A[:2])
        assert all(sm(abs(A[k]-p[i][k]),'.011')for k in range(2))
        choices.append((z,A))
    return choices
@functools.lru_cache(None)
def classify(i,u,j,v):
    pairs=[distance(a,b) for _,a in options(i,u)for _,b in options(j,v)]
    return min(d[0]for d in pairs),max(d[1]for d in pairs)
near=[(i,j)for i in range(n)for j in range(i)
      if not any(big(abs(p[i][k]-p[j][k]),'1.45')for k in range(2))]
assert big((pt('1.45')-pt('.022'))*(pt('1.45')-pt('.022')),2)
def signcheck(C):
    m=moves(C)
    for i,t in enumerate(m):options(i,t)
    g=K;clashes=[]
    for i,j in near:
        lo,hi=classify(i,m[i],j,m[j])
        g=min(g,lo)
        if hi<0 and not m[i][2] and not m[j][2]:
            assert F(source[i][2])==F(source[j][2])==0
            clashes.append((j,i))
    if clashes:return clashes,g
    assert g>0,(C,g)
    return [],g
solo={i:signcheck([i])for i in centers}
assert all(not x[0] for x in solo.values())
admit=[];hist=collections.Counter();reject={};mins=[]
for C in quads:
    bad,g=signcheck(C)
    hist[len(bad)]+=1
    if not bad:
        admit.append(C);mins.append(g)
    else:
        reject[C]=bad
assert len(admit)==168 and len(reject)==1512
paid=(20,115,152,211)
decoy=(158,210,164,215)
assert paid in admit and decoy in reject
def witness(C):
    m=moves(C)
    return [options(i,t)[int(i in C and C.index(i)%2)][0]for i,t in enumerate(m)]
ctl=physical(witness(paid),wctrl)
padded=[(repr(float(x)*1.0000002),repr(float(y)*1.0000002),a) for x,y,a in source]
base=physical(padded,'15.56363')
packet=dict(seed='none; deterministic',pins=pins,guard_w='15.558626',scale=K,bridges=results,
    wider_204=alt,free=types[()],crossings={'%d,%d'%e:types[e]for e in edges},minimum_departure_quartets=len(quads),
    calibration=dict(padded=base,paid=ctl,selected=paid,decoy=decoy,decoy_conflicts=reject[decoy],
      control_w=wctrl,individual_placements=len(solo),signs_per_quartet=16,admitted=admit,
      rejected=len(reject),clash_histogram=hist,least_passing_near_pair_gap=min(mins),near_pairs=len(near)))
dest=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
dest.write_text(json.dumps(packet,sort_keys=True,indent=2)+'\n')
print(sha(dest),ctl,base,hist,min(mins))
print('cpu',time.process_time(),'peak RSS KiB',resource.getrusage(0).ru_maxrss)

