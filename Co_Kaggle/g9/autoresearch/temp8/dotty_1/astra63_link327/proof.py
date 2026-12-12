
"""S13 n327 local chain and transverse-capacity proof. No guessed LP status is accepted."""
import csv,hashlib,math,time,json,sys
from itertools import product,combinations
from collections import defaultdict,Counter
from pathlib import Path
from fractions import Fraction as F
BS=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
assert hashlib.sha256(BS.read_bytes()).hexdigest()==SOURCE
raw=[]
for r in csv.DictReader(BS.open()):
    if r['n']=='327':
        assert int(r['square_id'])==len(raw)
        raw.append(tuple(r[k]for k in ('x','y','angle')))
    if len(raw)==327:break
assert len(raw)==327
S=10**9; W=18578782191; R=90000010; UR=200000010
Q=350704300; QC=(339450000,414220000)
assert W>F('18.578782190151947')*S
cent=[tuple(round(F(z)*S) for z in row[:2]) for row in raw]
A=set(i for i,row in enumerate(raw) if F(row[2])==0);Xh=set(range(327))-A
assert len(A)==274 and len([i for i in Xh if i<200])==37

groups=[[302,301,303,299,294],[321,320,318,316,317],[106,83,67,54,43],[113,91,73,59,46],[118,93,76,61,48],[126,100,82,65,49]]

TT={i for g in groups for i in g[1:4]}
E=(360400000,360650000)
B=(385580000,385825000)
C=(386010000,386260000)
def box(i,chain):
    if i in A:return (0,0)
    if i in TT:return QC if chain else (QC[0],Q)
    if i in (77,89,64,71):return E
    if i in (62,68):return B
    if i in (66,69):return C
    raise AssertionError(i)
def pathlist():
    ans={}
    for k in range(4):
        axis=k%2
        def z(i):return cent[i][axis]*(1 if k<2 else -1)
        for i in sorted(A,key=lambda i:(z(i),i)):
            prev=[j for j in A if z(j)<z(i)-990000000 and abs(cent[j][1-axis]-cent[i][1-axis])<590000000]
            ans[k,i]=max([ans[k,j] for j in sorted(prev)]+[[]],key=len)+[i]
            assert min(z(i)-z(j) for j in prev+[i])>=0
    return ans
paths=pathlist()
def arms(g):
    i,j=groups[g][0],groups[g][-1]
    return [(0,i),(3 if g<2 else 1,i),(2,j),(1 if g<2 else 3,j)]
def shift(i,ks=None):
    if i in Xh:return (-R,-R),(R,R)
    a=[-UR,-UR]; b=[UR,UR]
    for k in range(4):
        if ks!=None and (k,i) not in ks:continue
        axis=k%2; bound=S*len(paths[k,i])-S//2; x=cent[i][axis]
        if k<2:a[axis]=max(a[axis],bound-x)
        else:b[axis]=min(b[axis],W-bound-x)
        assert a[axis]<=b[axis]
    return tuple(a),tuple(b)
def normal(q): # floor scaled cos(theta), sin(theta)
    return ((S*S-q*q)*S//(S*S+q*q),2*S*S*q//(S*S+q*q))
def support(a,b):
    # min h=(1+cos(d)+|sin(d)|)/2 at a corner or d=0
    if max(a[0],b[0])<=min(a[1],b[1]):return S
    def h(p,q):
        c1,s1,den1=S*S-p*p,2*S*p,S*S+p*p
        c2,s2,den2=S*S-q*q,2*S*q,S*S+q*q
        return S//2 + S*(c1*c2+s1*s2+abs(c1*s2-s1*c2))//(2*den1*den2)
    return min(h(x,y) for x in a for y in b)
def fan(i,j,tgt=(0,0),group=None):
    # exact interval projection of all signed axes; accepted rows concern shifts from cent
    cap=group!=None; ks=arms(group) if cap else None
    d=[cent[j][a]-cent[i][a]for a in (0,1)]
    f,g=shift(i,ks); h,k=shift(j,ks)
    lx,ly=h[0]-g[0],h[1]-g[1];hx,hy=k[0]-f[0],k[1]-f[1]
    disk=i in Xh and j in Xh
    def bound(ax,bx,ay,by):
        if disk:return (math.isqrt(max(ax*ax,bx*bx)+max(ay*ay,by*by))+1)*2*R
        return max(ax*lx,ax*hx,bx*lx,bx*hx)+max(ay*ly,ay*hy,by*ly,by*hy)
    best=None; masks=set();n=live=0
    for m,o in ((i,j),(j,i)):
        a,b=box(m,cap); oth=box(o,cap); step=500000 if cap else 10000
        for q in range(a,b+1,step):
            z=min(q+step,b);c0,s0=normal(q);c1,s1=normal(z)
            u,v,r,s=c1,c0+1,-s1-1,-s0
            lim=support((q,z),oth)*S
            for turn in range(4):
                n+=1
                gap=lim-max(u*d[0],v*d[0])-max(r*d[1],s*d[1])
                if gap<=bound(u,v,r,s):
                    live+=1;masks.add((m,turn))
                    need=gap-bound(u-tgt[0],v-tgt[0],r-tgt[1],s-tgt[1])
                    if best==None or need<best:best=need
                u,v,r,s=-s,-r,u,v
    assert live
    return sorted(masks),best,n,live
def proof():
    c,s,den=S*S-Q*Q,2*S*Q,S*S+Q*Q
    deficit=3*S*den-(W-16*S)*c-(W-17*S)*s
    assert deficit>0
    # h(theta_i,theta_j)-1 >= .445*|w_i-w_j| for w=tan(theta-T) on QC:
    # variation < .14 rad; sec^2 < 1.021. Taylor lower bound on cos+sin.
    assert 2*(QC[1]-QC[0])*S<(14*S//100)*(S*S+QC[1]*QC[0])//S
    assert (1-F('.14')**2/2)**2*F('1.021')>1
    assert (1-F('.14')/2-F('.14')**2/6)/2>F('.445')*F('1.021')
    allout=[];hit=defaultdict(set)
    for g,ids in enumerate(groups):
        arm=arms(g);pa=[paths[z] for z in arm];lens=[len(x)for x in pa]
        for x in set(sum(pa,[])+ids[1:4]):hit[x].add(g)
        for i,j in zip(ids,ids[1:]):
            masks,nul,n,k=fan(i,j,group=g)
            assert all(m in Xh and l==(0 if g<2 else 1)for m,l in masks)
        # Work with endpoints moved to their best possible unit-square supporting corners.
        q=[list(cent[i]) for i in ids]
        q[0]=[lens[0]*S,(W-lens[1]*S if g<2 else lens[1]*S)]
        q[-1]=[W-lens[2]*S,(lens[3]*S if g<2 else W-lens[3]*S)]
        u=(c,-s) if g<2 else (s,c)
        v=(s,c) if g<2 else (-c,s)
        def proj(a,b):return a[0]*b[0]+a[1]*b[1]
        dd=[(y[0]-x[0],y[1]-x[1])for x,y in zip(q,q[1:])]
        assert sum(proj(x,u)for x in dd)==3*S*den-deficit
        tau=[proj(x,v)for x in dd]
        total=sum(tau);assert total>0
        margin=[]
        for i,j in product((0,1),(1,2)):
            for h in product((0,1),repeat=3):
                if len(set(h))==1:continue
                z=[h[0],h[i],h[j],h[2]]
                change=sum(abs(a-b) for a,b in zip(z,z[1:]))
                penalty=445000000*den*sum(abs(a-b)for a,b in zip(h,h[1:]))
                bound=sum(k*x for k,x in zip(z,tau))+penalty-R*den*change
                assert bound>total
                margin.append(bound-total)
        allout.append(dict(roles=ids,rails=pa,total=float(F(total,S*den)),cut_margin=float(F(min(margin),S*den))))
    assert max(map(len,hit.values()))==2
    crosses=sorted(i for i,v in hit.items()if len(v)==2)
    cuts=[c for c in combinations(crosses,3)if len(set.union(*(hit[i]for i in c)))==6]
    return dict(angle_T_deg=math.degrees(2*math.atan(Q/S)),width_deficit=float(F(deficit,S*den)),chains=allout,
        two_way_crossings={str(i):sorted(hit[i])for i in crosses},cuts=cuts,seat_count=len(set(hit)&A))
# second transverse certificate
# (first label, second label, representative positive half-angle q, quarter turn)
seam=[(61,62,385702000,2),(61,64,360523000,0),(61,76,345100000,3),
      (62,68,385702000,2),(64,73,360523000,0),(66,69,386133000,0),
      (66,83,345100000,2),(68,69,385702000,2),(71,73,360523000,2),
      (71,74,360523000,0),(75,77,360523000,0),(76,93,345100000,3),
      (77,82,360523000,0),(82,89,360523000,0),(83,89,360523000,2),
      (83,106,345100000,3),(93,118,345100000,3)]
def transverse(multipliers=None):
    ids=sorted({x for row in seam for x in row[:2]});dim=len(ids)*2
    bounds=[z for i in ids for z in zip(*shift(i))]
    rows=[];rhs=[];cols=[]
    for i,j,q,k in seam:
        a,b=normal(q);b=-b
        for _ in range(k):a,b=-b,a
        mm,need,n,live=fan(i,j,(a,b))
        row=[0]*dim
        for z,sg in ((i,-1),(j,1)):
            off=ids.index(z)*2;row[off]=sg*a;row[off+1]=sg*b
        rows.append(row);rhs.append(need)
        cols.append(dict(ids=[i,j],normal=[a,b],active=mm,bins=n,retained=live,projected_rhs=need))
    if multipliers==None:
        import numpy as np
        from scipy.optimize import linprog
        T=linprog(np.r_[np.zeros(dim),1.],A_ub=-np.c_[np.array(rows)/S,np.ones(len(rows))],
                    b_ub=-np.asarray(rhs,dtype=float)/(S*S),bounds=[(a/S,b/S)for a,b in bounds]+[(None,None)],
                    method='highs',options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
        assert T.success
        multipliers=[int(round(x*1e11))for x in -T.ineqlin.marginals]
    assert len(multipliers)==len(seam) and all(type(x)==int and x>=0 for x in multipliers)
    sumrow=[sum(w*h for w,h in zip(multipliers,c))for c in zip(*rows)]
    gap=sum(w*h for w,h in zip(multipliers,rhs))-sum(max(a*x,a*y) for a,(x,y) in zip(sumrow,bounds))
    assert gap>0,(gap,multipliers)
    return dict(multipliers=multipliers,seam=cols,sum_gap=gap,normalized_gap=float(F(gap,S*S*sum(multipliers))),
        anchors={str(i):[paths[k,i]for k in range(4)]for i in ids if i in A},
        angular_bins=sum(c['bins']for c in cols))
def run(out,verify):
    start=time.process_time();r=proof();print('six chains',r['angle_T_deg'],r['width_deficit'],len(r['cuts']))
    f=out/'proof.json';prior=json.loads(f.read_text())if verify else None
    r.update(transverse(prior['multipliers'] if verify else None))
    payload=json.dumps(r,sort_keys=True,indent=2)+'\n'
    if verify:assert payload==f.read_text()
    else:out.mkdir(exist_ok=True,parents=True);f.write_text(payload)
    print('transverse',r['normalized_gap'],r['angular_bins'],'elapsed CPU',time.process_time()-start)
if __name__=='__main__':run(Path(sys.argv[1]),'--verify'in sys.argv)

