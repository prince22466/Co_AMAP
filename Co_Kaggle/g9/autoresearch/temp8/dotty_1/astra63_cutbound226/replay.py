"""n227 to n226: one actual deletion and a charge on simultaneous departures. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def sha(f):
    name=str(f)
    p=Path('submissions')/name if name=='submission_13.csv' else (here.parent/name.removeprefix('dotty_1/') if name.startswith('dotty_1/') else Path(f))
    return hashlib.sha256(p.read_bytes()).hexdigest()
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



import numpy as np
n=227
with open('submissions/submission_13.csv') as f:
    source=[tuple(r[h] for h in ('x','y','angle')) for r in csv.DictReader(f) if r['n']==str(n)]
assert len(source)==n
rows=[tuple(map(rat,t)) for t in source]
p=[r[:2]for r in rows]
T=pt('15.535534')  # strict outward rounding
z=pt('.998')
assert sm(z*pt('1.002'),1)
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
assert sm(pt('.15')+pt('.05')+pt('.000001'),'.207')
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
    assert big(P[0]-loc(lhs,'.05')[0],0) and sm(P[1]-loc(lhs,'.05')[1],0)
    assert big(Q[1]-loc(rhs,'.05')[1],0) and sm(Q[0]-loc(rhs,'.05')[0],0)
    return (P,Q),[a,b,c,d]

def arm(ch,r):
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
        xy,dt=('.010' if r==3 else '.030' if r==6 else '.040'),'.010'
        boxes[i]=loc(i,xy)
        da=pt(dt).h
        ex[i]=cs(rows[i][2]+I(-da,da));ey[i]=off(ex[i])
        s[i]=dot(ex[i],G)
        assert big(s[i],'-.10') and sm(s[i],'.05')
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
        U=tuple(sign*v for v in diff(boxes[i],loc(j,'.05')))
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
    assert final>0
    return out|dict(method='signed',joints=losses,ends=ends,slack_before_end_charge=slack,excess=final)

# Meet eight load constraints, then account for the actual lost role.
results=[arm(ch,i+1)for i,ch in enumerate(bridges)]
families=[set(sum(r['rails'],[])+r['bridge'])for r in results]
inc=[tuple(k for k,r in enumerate(families) if i in r)for i in range(n)]
mask=[sum(1<<j for j in I)for I in inc]
C={i for i in range(n)if len(inc[i])==2}
assert all(len(f)==28 for f in families)
assert max(map(len,inc))==2
assert all(inc.count(e)==2 for e in itertools.combinations(range(8),2))
ends={j for b in bridges for j in b[::4]}
tilted={j for k,b in enumerate(bridges) if k not in [1,6]for j in b[1:4]}
assert len(C)==56 and C.isdisjoint(ends|tilted)
assert inc[211]==(3,4) and inc[201]==(3,) and inc[202]==(4,) and not inc[57]
assert all(F(source[i][2])==0 for i in ends)
assert all(F(source[i][2])==F(SWING) for i in tilted)
nbr={}
for i in sorted(C):
    nbr[i]=set()
    for k,s in itertools.product((0,1),(-1,1)):
        js=[j for j in range(n)if sm(abs(p[j][k]-p[i][k]-s),'.000001')
                and sm(abs(p[j][1-k]-p[i][1-k]),'.000001')]
        assert len(js)==1
        nbr[i].add(js[0])
    assert len(nbr[i])==4
assert 1414**2<2*10**6<1415**2
for r in map(pt,('.15','1.25')):
    sq=1+r*r-pt('1.414')*r
    assert sm(sqrtrange(sq)+pt('1.415')*pt('.050001'),1)

def coverage(k,elbow):
    # At each pivot row, choose its least indexed as-yet-unselected
    # hitter and forbid lesser candidates permanently. No permutations.
    m=mask
    bit=[1<<i for i in range(n)]
    L=[sorted(r) for r in families]
    def visit(D,one,multi,ban):
        if len(D)==k:
            if one==255:yield D,multi
            return
        if len(D)*2+8-one.bit_count()>2*k:return
        if one==255:
            assert len(D)+1==k
            for i,bi in enumerate(bit):
                if not ban&bi:yield D+(i,),multi|m[i]
            return
        r=(255-one)&-(255-one)
        for i in L[r.bit_length()-1]:
            if ban&bit[i]:continue
            ban|=bit[i]
            yield from visit(D+(i,),one|m[i],multi|(one&m[i]),ban)
    if elbow:
        return visit((201,202,211),24,24,sum(1<<j for j in (201,202,211)))
    return visit((),0,0,0)
def active(k,elbow):
    G=collections.Counter()
    for D,multi in coverage(k,elbow):
        V=tuple(sorted(i for i in D if i not in C or not nbr[i].isdisjoint(D) or not mask[i]&~multi))
        B=tuple(i for i in V if i in C and mask[i]&~multi)
        G[V,B]+=1
    return G

def hinges(L):
    # Centered from the lower left of the local 2x2 L.
    c,s=cs(-pt(SWING));h=(c+s)/2; v=2-h-1/(c+s)
    return [(5+h-L/2,L/2-7+v,pt(SWING)),
            (7-v-L/2,L/2-5-h,pt(SWING))]
M=1000000
def micro(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K
    return x
def signatures(elbow,z=20000):
    # Every square omitted in Q(x,y) is guaranteed to conflict if
    # retained, using disk vs disk and selected disk vs square tests.
    # Encode ascending blocker IDs as digits in base 256.
    q=np.arange(-7268000,7268000,z,dtype=np.int64)
    assert big(pt('7.268'),T/2-pt('.5')) and z%2==0
    Q=np.zeros((len(q),len(q)),dtype=np.int64)
    t=np.zeros(Q.shape,dtype=np.int32)
    cub=np.zeros_like(t);solid=np.zeros_like(t)
    off=rows+(hinges(pt('15.530534')) if elbow else [])
    for i,(realx,realy,angle) in enumerate(off):
        x,y=micro(realx),micro(realy)
        d= (40000 if i in tilted else 50000) if i<n else 20000
        xs=slice(*np.searchsorted(q,[x-M-z,x+M]))
        ys=slice(*np.searchsorted(q,[y-M-z,y+M]))
        u=np.maximum(abs(q[xs]-x),abs(q[xs]+z-x))[:,None]+1
        v=np.maximum(abs(q[ys]-y),abs(q[ys]+z-y))[None,:]+1
        blk=(u+d)**2+(v+d)**2<M*M
        if i in ends or i in tilted or i>=n:
            # 0.01 rad for the held paid L pair and a conservative
            # relaxation even for endpoints (.002). Independent angles.
            theta=10000
            c0,s0=map(micro,cs(angle))
            xx=(q[xs]-x+z//2)[:,None]; yy=(q[ys]-y+z//2)[None,:]
            P=(d+z//2+2)*(abs(c0)+abs(s0))
            A=1+(np.abs(xx*c0+yy*s0)+P)//M
            B=1+(np.abs(yy*c0-xx*s0)+P)//M
            A,B=A+4+(B*theta)//M,B+4+(A*theta)//M
            blk|=(np.maximum(A-500000,0)**2+np.maximum(B-500000,0)**2<500000**2)
        if i>=n:
            solid[xs,ys][blk]=1
            continue
        t[xs,ys][blk]+=1
        Q[xs,ys][blk]=256*Q[xs,ys][blk]+1+i
        if i in C:
            h=(u<=150000)&(v<=150000)
            assert np.all(blk[h]) and not np.any(cub[xs,ys][h])
            cub[xs,ys][h]=i+1
    assert t.max()<=6 and t.min()>=1, (t.min(),t.max())
    Q=Q*256+cub
    arg=np.argsort(Q.ravel(),kind='stable')
    arg=arg[~solid.ravel()[arg].astype(bool)]
    U,t=np.unique(Q.ravel()[arg],return_index=True)
    def decode(h):
        r=[]
        while h:r.append(h%256-1);h>>=8
        return tuple(sorted(r))
    J={}
    for i,b,e in zip(U,t,list(t[1:])+[len(arg)]):
        u0,b1=np.divmod(arg[b:e],len(q))
        J[(decode(int(i)//256),int(i)%256-1)]=np.stack((q[u0],q[b1]),axis=1)
    return J

def clique(boxes,k):
 n=len(boxes)
 if n<k:return False
 mat=[]
 for i,(l,d,r,u) in enumerate(boxes):
    m=0
    for j in range(i):
        x,y,X,Y=boxes[j]
        dx=max(r-x,X-l);dy=max(u-y,Y-d)
        if dx*dx+dy*dy>=10**12:m|=1<<j
    mat.append(m)
 def dfs(a,c):
    if c==1:return bool(a)
    while a.bit_count()>=c:
        i=a.bit_length()-1
        a^=1<<i
        if dfs(a&mat[i],c-1):return True
    return False
 return dfs((1<<len(boxes))-1,k)

def bound(k,elbow,mandatory,G,J,expected,z=20000):
    # For B, exactly the still-active double crossings with a row
    # private among this set, an enabled cubical return restores a load.
    assert sum(G.values())==expected
    demand=k-1-2*mandatory
    bad={}
    for (D,B),count in G.items():
        w=tuple((v,i)for r in range(1,len(D)+1)for v in itertools.combinations(D,r)
                for i in [-1]+[i for i in v if i in C and i not in B]if (v,i)in J)
        bad[w]=bad.get(w,0)+count
    levels=[]
    for group in [25,10,5,3]:
        cache={};new={}
        def split(t):
            if t in cache:return cache[t]
            A=J[t]; h=group*z
            assert 2*h*h<M*M
            u=A[:,0]//h*10000+A[:,1]//h
            q=np.argsort(u,kind='stable')
            f=np.unique(u[q],return_index=True)[1]
            l=np.minimum.reduceat(A[q],f,axis=0);r=np.maximum.reduceat(A[q],f,axis=0)+z
            B=np.hstack([l,r]).tolist()
            cache[t]=B
            return B
        for w,count in bad.items():
            A=sum((split(t)for t in w),[])
            if clique(A,demand):new[w]=count
        levels.append(dict(pitch=group*z,masks=len(bad),survivor_masks=len(new),remaining_sets=sum(new.values())))
        bad=new
        if not new:break
    assert not bad
    sizes=collections.Counter()
    for (D,B),num in G.items():sizes[len(D)]+=num
    return dict(sets=sum(G.values()),cores=len(G),active_count_hist=sizes,release=k,elbow=elbow,
               paid_L=mandatory,demand=demand,signatures=len(J),levels=levels)

def decimal(z):return repr(float(F(z.l+z.h,2*K)))
def calibrate():
    W0=pt('15.563625652325179')
    base=[(decimal(x*pt('1.0000002')),decimal(y*pt('1.0000002')),t)for (x,y,_),(_,_,t)in zip(rows,source)]
    cases={}
    for title,j in [('idle',57),('loaded',211),('paid',211)]:
        trial=list(base)
        if title=='paid':
            for i,(x,y,t)in zip([201,202],hinges(W0)):
                trial[i]=(decimal(x*pt('1.0000002')),decimal(y*pt('1.0000002')),SWING)
        trial.pop(j)
        ctl=physical(trial,'15.56363')
        ctl['pose_hash']=hashlib.sha256(json.dumps(trial,separators=(',',':')).encode()).hexdigest()
        ctl['deleted']=j;ctl['bridge_hits']=[i+1 for i in inc[j]]
        cases[title]=ctl
    return cases

def main():
    report=dict(pins=pins,source_n=227,goal_n=226,seed=0,stochastic=False,
               unit=K,guard='15.535534',cellunit=M,arms=results,
               witnesses=calibrate(),hist=dict(collections.Counter(map(len,inc))))
    grids=[signatures(False),signatures(True)]
    tests=[]
    for k,elbow,paired,exp in [(4,False,False,1680),(5,False,False,1701840),
                              (6,True,False,120),(7,True,True,112980)]:
        G=active(k,elbow)
        test=bound(k,elbow,paired,G,grids[int(paired)],exp)
        tests.append(test)
        print(test,flush=True)
    report['covers']=tests
    out=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    out.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(sha(out),'CPU',time.process_time(),'Max RSS KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()

