"""n209: quotient stresses and certified support alternatives. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def sha(f):return hashlib.sha256((Path("submissions")/f if f=="submission_13.csv" else Path(f)).read_bytes()).hexdigest()
pins={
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



from decimal import Decimal as D, localcontext
from math import comb
from functools import lru_cache
from verifier import span
with open('submissions/submission_13.csv')as f:
    source=[t for t in csv.DictReader(f)if t['n']=='209']
assert [int(r['square_id'])for r in source]==list(range(209))
base=[tuple(q[k]for k in ('x','y','angle'))for q in source]
p=[tuple(map(rat,t))for t in base]
xy=[(x-p[179][0],y-p[179][1])for x,y,a in p]
tilt={i for i,t in enumerate(p)if sm(t[2],'-.1')}
assert len(tilt)==97
groups=[tuple(range(i,i+4))for i in [*range(0,88,4),175,99,103,107,117,121,125,129,135,139,147,151,155,159,167,171]]+[
    (180,88,89,181),(183,143,144,182),(184,133,134,206),(186,163,164,185),(187,189,145,146),
    (190,191,115,116),(195,113,114,198),(197,188,111,112),(199,196,90,91),(201,204,93,94),
    (203,193,92,200),(205,207,95,96),(208,97,98,202),(194,165,166,192)]
perm={i:t[(j+1)%4]for t in groups for j,i in enumerate(t)}
perm[179]=179
assert len(groups)==52 and sorted(perm)==list(range(209)) and len(set(perm.values()))==209
assert all((i in tilt)==(perm[i] in tilt) for i in perm)
def rot(i,t):
    for _ in range(t%4):i=perm[i]
    return i
def rxy(pair,t):
    x,y=pair
    for _ in range(t%4):x,y=-y,x
    return x,y
def tolocal(i,t):return rxy(xy[rot(i,t)],-t)
def hull(v):
    v=list(v); return I(min(q.l for q in v),max(q.h for q in v))
@lru_cache(None)
def bounds(i):
    Q=[tolocal(i,t)for t in range(4)]
    return tuple(hull(v) for v in zip(*Q))
def physical(rows,ok=True):
    Q=[tuple(map(rat,t))for t in rows]; n=len(Q)
    assert n==209
    gap=10*K;cnt=0;bad=[]
    for i,(x,y,a)in enumerate(Q):
        for j in range(i):
            low,high=distance(Q[i],Q[j])
            gap=min(gap,low);cnt+=1
            if high<0:bad.append([j,i])
    if ok: assert gap>0,gap
    else: assert len(bad)>0
    v=audit(rows)
    assert all((e['why']=='ok' and e['side'] is not None)==ok for e in v.values())
    side=max(max((p[i]+H(p[2])).h for p in Q)-min((p[i]-H(p[2])).l for p in Q) for i in range(2))
    return dict(pairs=cnt,min_gap_floor=gap,side_ceiling=side,overlaps=len(bad),first=bad[:4],v20=v)
def controls():
    with localcontext()as ctx:
        ctx.prec=52
        # Scale the centers only to test wall closure failure, with and without a C4-breaking alternating shear.
        T=[[],[]]
        for j,(x,y,a)in enumerate(base):
            x=(D(x)-D(base[179][0]))*D('.99959')
            y=(D(y)-D(base[179][1]))*D('.99959')
            T[0].append((str(x),str(y),a))
            if j<88:
                dx,dy=rxy((D('.00038')*(-1)**j,0),j%4)
                x+=dx; y+=dy
            T[1].append((str(x),str(y),a))
        orig=physical(base); neg=[physical(r,False)for r in T]
        assert all(r['side_ceiling']<pt('14.9363224412595').l for r in neg)
    return dict(source=orig,narrow=neg[0],alternating=neg[1],scale=K)

def edge_paths():
 return {
 'A48':[['R',48,155,121,107,205],['E',176,60,56,52,48],['-E',176,172],['N',172,136,191],['W',172,140,122,126,118,113],['F',47,40,36,16,48]],
 'A80':[['R',80,147,117,99,199],['E',194,180,84,80],['L-',193,196,204,207,188,191,189,194],['T',194],['F',45,41,29,8,56,68,80]],
 'B':[['R',64,159,125,103,201],['E',168,76,72,68,64],['L-',97,100,104,108,130,136,168],['T',168,189],['F',179,44,32,12,52,64]],
 'cap':[['T',159,147,184]],
 'aux':[['E',44,40],['F',47,40],['T',155,159],['R',151,139,129,197],['R',48,151]],
 'C0':[['R',0,171,135,190],['E',16,20,0],['F',11,4,0],['-F',11,15,19]],
 'C48':[['E',41,32,16],['E',176,60,56,52,48],['-E',176,172],['N',172,136,191],['W',172,140,122,126,118,113],['F',40,36,16,48],['R',48,155,121,107,205]],
 }

def press(c,s,h):
    k=(1+c+s)/2
    P=c*(3+k+(F(13,2)-h)*c+(F(3,2)-h)*s)+5*s+F(7,2)+k-h
    p0=2*c+4*s+F(5,2)+k-h
    p48=F(7,2)+k-h+c*(4+k+(F(11,2)-h)*c+(F(5,2)-h)*s)
    Q=s*p0+(c-s)*(5*s+p48)
    return P,Q
def bern(f,degree,a,b):
    # Newton forward interpolation at equally spaced rational samples.
    ys=[f(a+(b-a)*i/degree)for i in range(degree+1)]
    poly=[F(0)]*(degree+1)
    prod=[F(1)]
    for i in range(degree+1):
        for j,q in enumerate(prod):poly[j]+=ys[0]*q
        prod=[(degree*x-i*y)/(i+1) for x,y in zip([F(0)]+prod,prod+[F(0)])]
        ys=[z-y for y,z in zip(ys,ys[1:])]
    # power coefficients -> Bernstein on [0,1].
    return [sum(poly[k]*comb(i,k)/comb(degree,k)for k in range(i+1))for i in range(degree+1)]
def tilt_bound():
    # z=tan(beta/2), cos=(1-z²)/(1+z²), sin=2z/(1+z²)
    # P has degree <=2, Q <=3 in sin,cos.
    split=abs(pt(base[0][2]))
    c,s=cs(split)
    q=s/(1+c)
    root=F(q.l+q.h,2*K)
    assert 0<root<F(5,12) and F(17,12)**2>2
    def tests(width,a,b,k):
        d=(2,3)[k]
        def f(z):
            t=1+z*z
            return press((1-z*z)/t,2*z/t,F(width)/2)[k]*t**d
        co=bern(f,2*d,a,b)
        assert min(co)>0,(a,b,co)
        return dict(width=width,lo=str(a),hi=str(b),test='PQ'[k],min_scaled=[x.numerator*K//x.denominator for x in co])
    floor='14.94132244125928'
    return [tests(floor,F(0),root,0),tests(floor,root,F(5,12),1),
            tests('14.936323',F(0),F('.175'),0),tests('14.936323',F('.16'),F(5,12),1)]

def ns(c,s):
    return {'R':(pt(1),pt(0)),'T':(pt(0),pt(1)),'W':(pt(-1),pt(0)),'S':(pt(0),pt(-1)),
            'E':(c,-s),'F':(s,c),'-E':(-c,s),'-F':(-s,-c)}
def dot(x,y):return x[0]*y[0]+x[1]*y[1]
def diff(x,y):return x[0]-y[0],x[1]-y[1]
def role(i):return i in tilt
def face(A):
    return {'L-':'R','N':'T'}.get(A,A)
def edges(path):
    for w,*ids in edge_paths()[path]:
        for i,j in zip(ids,ids[1:]):yield face(w),i,j
def orbits():
    c,s=cs(abs(pt(base[0][2])));n=ns(c,s);k=(1+c+s)/2
    rawlabel=['A48','A80','B','C0','C48']
    def pairs(arm,j):
        return {tuple(sorted([rot(x,j),rot(y,j)])) for _,x,y in edges(arm)}
    inc=[pairs('A48',j)|pairs('A80',j+2)for j in range(4)]
    inc+=[pairs('B',j)|pairs('B',j+2)for j in range(2)]
    assert sum(map(len,inc))==len(set.union(*inc))
    def orientation(j):return sorted(min(tuple(sorted((rot(x,t),rot(y,t))))for t in range(4))for x,y in inc[j])
    assert not set(orientation(0))&set(orientation(5))
    assert all(orientation(j)==orientation(0) for j in range(4))
    cuts=0
    for A in rawlabel:
        for w,i,j in edges(A):
            rhs=1 if role(i)==role(j)else k
            for t in range(4):
                gap=dot(n[w],diff(tolocal(j,t),tolocal(i,t)))-rhs
                assert sm(abs(gap),'1e-11'),(A,i,j,t,gap)
                cuts+=1
    walls=0
    for A in rawlabel:
        for w,*ids in edge_paths()[A]:
            if w not in ('L-','R','W','N','T'):continue
            u='W'if w=='L-'else face(w);i=ids[0 if w=='L-'else -1]
            for t in range(4):
                h=dot(n[u],tolocal(i,t))+pt('.5')
                assert sm(abs(h-pt('14.9413224412595')/2),'1e-11')
                walls+=1
    return dict(pairs_checked=cuts,wall_checked=walls,
                unique_pairs=[len(z) for z in inc],all_disjoint=len(set.union(*inc)),
                labels={k:v for k,v in edge_paths().items()if k!='aux'})
def admissible(arm,angle,dist,side,extra,allowed):
    # For every mandatory pair, exclude all other witness normals.
    # Boxes extend over every independently shifted center in all arms.
    n=ns(*cs(angle));caps={}
    for A in arm:
        for w,i,j in edges(A):
            X,Y=diff(bounds(j),bounds(i))
            X+=I(-2*dist.h,2*dist.h);Y+=I(-2*dist.h,2*dist.h)
            faces={'R','T','W','S'} if not role(i)or not role(j)else set()
            if role(i)or role(j):faces.update(('E','F','-E','-F'))
            assert w in faces
            for f in faces:
                if f==w:continue
                if role(i)==role(j):
                    rhs=(side+extra)/2 if 151 in [i,j] else side
                else:
                    ax=extra if 151 in [i,j]else side
                    t=2*H(angle)
                    rhs=(side+t*ax)/2 if f in {'E','F','-E','-F'} else (ax+t*side)/2
                slack=rhs-dot(n[f],(X,Y))
                if slack.l<=0:
                    caps[i,j,f]=min(caps.get((i,j,f),K),slack.l)
                    if allowed is not None:assert (i,j,f) in allowed,(A,i,j,f,angle,slack)
    return caps

def guard(small=False,stretch=False):
    assert small or not stretch
    a0='.007' if stretch else '.00033' if small else '.00006'
    r='.11' if stretch else '.115' if small else '.076'
    z=1-pt(a0);w=z*pt('.996');dist=pt(r)
    assert sm(2*H(pt(a0))*z,1)
    assert sm(2*H(pt('.004'))*w,1)
    # First ensure that the actually paid poses satisfy the reference windows.
    used=set()
    for arm in (['B','cap']if small else ['B','cap','C0','C48','aux']):
        for f,i,j in edges(arm):
            for m in [i,j]:
                for t in range(4):
                    u=rot(m,t)
                    if not small or t%2==0:used.add(u)
                    if role(u):assert sm(abs(p[u][2]-p[0][2]),'1e-12')
                    else:assert sm(abs(p[u][2]),'.004' if m==151 else a0)
    alternatives={(64,159,'E'),(64,159,'F'),(168,76,'R'),(0,171,'E'),(41,32,'F'),(32,16,'F'),
                  (176,172,'W'),(48,155,'F'),(48,151,'E')}
    count=set()
    for lo,hi in [('.20','.26'),('.26','.32'),('.32','.34'),('.34','.37'),('.37','.40'),('.40','.43'),('.43','.46')]:
        if stretch and lo in ['.20','.43']:continue
        if small and not stretch and lo!='.26':continue
        arms=['B','cap']if small or F(lo)<F('.34')else['B','cap','C0','C48','aux']
        count.update(admissible(arms,span(lo,hi),dist,z,w,alternatives))
    assert (alternatives if not small else {(64,159,'E'),(64,159,'F'),(168,76,'R')})==count
    h=pt('14.82' if stretch else '14.936323')/2
    def y(i):return bounds(i)[1]+I(-dist.h,dist.h)
    # All constants are outward: yguard below is an interval containing each relevant coordinate.
    Y={i:y(i) for i in [76,159,176,151,171]}
    def lim(a,part):
        c,s=cs(a);k=(1+c+s)*z/2
        # 168 is supported at x>=6.5z-h and y<=h-1.5z.
        e76a=c*(pt('6.5')*z-h)-s*(h-pt('1.5')*z)+k
        e76b=c*(pt('6.5')*z-h+k)-s*Y[76]
        e64=I(min(e76a.l,e76b.l))+3*z
        X=h-pt('3.5')*z
        u64alt=c*X-s*Y[159]-k  # alternate #64→159 along E
        v64x=(X-k-c*e64)/s
        v64f=s*X+c*(h-pt('2.5')*z)-k
        V=I(max(v64x.h,v64f.h))
        ret=[e64-u64alt]
        if part==0:return ret+[5*z-V]
        e176a=c*(pt('5.5')*z-h)-s*(h-pt('2.5')*z)+k
        e176b=c*(pt('5.5')*z-h+k)-s*Y[176]
        e48=I(min(e176a.l,e176b.l))+4*z
        v48x=(X-k-c*e48)/s
        if part==1:
            v48f=(s+c)*X-k
            U=I(max(v48x.h,v48f.h))
        else:
            # #151 may wear a smaller inscribed representative w.
            # #151 to right: #139→129→197; x151<=X+(z-w)/2.
            u48alt=c*(X+(z-w)/2)-s*Y[151]-(z+(c+s)*w)/2
            ret.append(e48-u48alt)
            U=I(v48x.h)
        ret.append(9*z-U-V) # F alternatives 41→32 and 32→16
        floor=5*z-U
        # d_max=u16,j max across four sectors. Bound the exit in this sector.
        ux=(h-pt('2.5')*z-k-2*c*z-4*s*z)/(c-s)
        ue=c*(h-pt('2.5')*z)-s*Y[171]-k-2*z
        return ret+[floor-ux,floor-ue]
    def sweep(lo,hi,q):
        r=lim(I(lo,hi),q)
        if all(z.l>0 for z in r):return 1,[v.l for v in r]
        assert hi-lo>K//10**8,(lo,hi,q,r)
        m=(lo+hi)//2
        a,A=sweep(lo,m,q);b,B=sweep(m,hi,q)
        return a+b,[min(s,t)for s,t in zip(A,B)]
    segments=[['.26','.43']]if stretch else [['.26','.312']]if small else [['.20','.34'],['.34','.373'],['.373','.46']]
    checks=[dict(beta=b,checks=sweep(pt(b[0]).l,pt(b[1]).l,k))for k,b in enumerate(segments)]
    neighbor={rot(i,1) for i in used}
    assert len(used)==(45 if small else 169)
    assert (used&neighbor=={103,104,105,106,179}) if small else (used==neighbor)
    return dict(width='14.82' if stretch else '14.936323',active=len(used),free=209-len(used),paid=sorted(used),adjacent=sorted(neighbor) if small else None,checks=checks,
                alternatives=sorted(count),xy=r,regular=a0,special=None if small else '.004',z=z.l,small=w.l)

if __name__=='__main__':
    out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    result=dict(pins=pins,physical=controls(),orbits=orbits(),bernstein=tilt_bound(),
                wide_tilt=guard(),source_tilt=guard(True),stretch=guard(True,True),scale=K)
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(sha(out))
