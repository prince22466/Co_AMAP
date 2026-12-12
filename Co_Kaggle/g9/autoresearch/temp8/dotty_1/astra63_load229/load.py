"""Exact integer/rational checks for S13 n229. Use Python with assertions enabled."""
from fractions import Fraction as F
import math,csv,hashlib,time,json,sys
from itertools import combinations,product
from collections import Counter,defaultdict
from pathlib import Path
BS=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
assert hashlib.sha256(BS.read_bytes()).hexdigest()==SOURCE
raw=[]
for z in csv.DictReader(BS.open()):
    if z['n']=='229':
        assert int(z['square_id'])==len(raw)
        raw.append(tuple(F(z[k]) for k in ('x','y','angle')))
    if len(raw)==229:break
assert len(raw)==229
S=10**22
W=F('15.644818083');assert W>F('15.644818082210202')
def cs(x):
    assert abs(x)<F(1,2)
    a=F(1);c=F(0);s=F(0)
    for k in range(25):
        b=a*(-1)**(k//2)
        if k%2:s+=b
        else:c+=b
        a*=x/(k+1)
    assert F(1,2)**25/math.factorial(25)<F(1,10**30)
    return round(c*S),round(s*S)
U=[cs(z[2])for z in raw]
P=[(round(x*S),round(y*S))for x,y,a in raw]
assert all(max(abs(x),abs(y))<8*S for x,y in P)
H=[(abs(c)+abs(s))//2 for c,s in U]
O=[min(p[j]-h for p,h in zip(P,H))for j in (0,1)]
M=[max(p[j]+h for p,h in zip(P,H))for j in (0,1)]
assert all(abs(F(b-a,S)-F('15.649818082210202'))<F('1e-14')for a,b in zip(O,M))
ref=[tuple(F(p[j]-O[j],S)for j in (0,1))for p in P]
ANG=[abs(z[2])for z in raw]
axial={i for i,a in enumerate(ANG)if a<F('.01')}
G={i for i,a in enumerate(ANG)if F('.1')<a<F('.47')}
B={i for i,a in enumerate(ANG)if a>F('.47')}
assert [len(axial),len(G),len(B)]==[166,45,18]
def sat(i,j,X=P,V=U):
    a,b=V[i];c,d=V[j]
    dx,dy=X[j][0]-X[i][0],X[j][1]-X[i][1]
    return 2*max(abs(dx*a+dy*b),abs(dx*b-dy*a),abs(dx*c+dy*d),abs(dx*d-dy*c))-(S*S+abs(a*c+b*d)+abs(a*d-b*c))
def survey():
    tol=S//10**7
    walls=[[i for i in range(229) if abs(P[i][a]+sign*H[i]-bound)<tol]for a in (0,1) for sign,bound in ((-1,O[a]),(1,M[a]))]
    vv=[sat(i,j) for i,j in combinations(range(229),2)]
    assert min(vv)>2000*S
    bridges=[[i,j]for i,j in product(sorted(G),sorted(B))if sat(i,j)<2*S*tol]
    assert bridges==[[157,161],[158,162],[159,160]]
    return dict(axes_exact=sum(t==0 for t in ANG),near_axis=sum(0<t<F('.01')for t in ANG),wall_order='L R B T',walls=walls,spans=[(b-a)/S for a,b in zip(O,M)],pairs=len(vv),nominal_min_gap=min(vv)/(2*S*S),active_bridges=bridges)

chains=[[9,134,133,132,131,65],[100,138,137,136,135,74],[106,142,141,140,139,82],[112,150,149,148,147,89],[118,154,153,152,151,95],[124,158,157,156,155,101],[197,170,169,168,167,113]]

r=F('.200000001');eps=F('.000018')
ell={i:1-ANG[i]-eps for i in axial}
assert min(ell.values())>F('.998')
def rail(k,seat):
    # Deterministic path proposal. Every used link is independently checked below.
    axis=k%2
    def pos(i):return ref[i][axis]*(1 if k<2 else -1)
    order=sorted(axial,key=lambda i:(pos(i),i));q={}
    for i in order:
        ph=[q[j]for j in sorted(q) if pos(j)+F('.95')<pos(i) and abs(ref[j][1-axis]-ref[i][1-axis])<F('.59')]
        q[i]=max(ph+[[]],key=len)+[i]
    return q[seat]
def rail_length(k,path):
    assert set(path)<=axial
    a=k%2
    for i,j in zip(path,path[1:]):
        assert (ref[j][a]-ref[i][a])*(1 if k<2 else -1)>2*r
        assert abs(ref[j][1-a]-ref[i][1-a])+2*r<(ell[i]+ell[j])/2
    return sum(ell[i]for i in path)
def post(i,kx,ky):
    pa=[rail(kx,i),rail(ky,i)];xy=[];lo=[];hi=[]
    for a,(k,path) in enumerate(zip((kx,ky),pa)):
        assert a==k%2 and path[-1]==i
        n=rail_length(k,path)
        z=n if k<2 else W-n
        x=ref[i][a];l=x-r;u=x+r
        if k<2:l=max(l,z-ell[i]/2)
        else:u=min(u,z+ell[i]/2)
        assert l<=u and u-ell[i]/2<=z<=l+ell[i]/2
        xy.append(z);lo.append(l);hi.append(u)
    return tuple(xy),pa,tuple(lo),tuple(hi)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def V(a):return (-a[1],a[0])
def norm2(a):return dot(a,a)
def cut(g):
    ids=chains[g];i,j=ids[0],ids[-1]
    C,left,_,_=post(i,0,3);D,right,_,_=post(j,2,1)
    d=sub(D,C);n2=norm2(d)
    assert n2<16
    rad=F(['.08','.10','.025','.08','.10','.015'][g])+F('.000000001')
    ang=[F('.16'),None,F('.076'),F('.16'),None,F('.076')][g]
    # The worst of (cos+sin-2 sin cos)/2 is (sqrt(2)-1)/2.
    off=F('.2071') if ang==None else (1-ang-ang**2/2)/2
    if ang==None:assert (2*off+1)**2<2
    results=[]
    for k in ids[1:5]:
        q=sub(ref[k],C)
        longitudinal=dot(d,q);side=abs(dot(V(d),q))
        assert longitudinal>0 and longitudinal<n2
        assert min(longitudinal,n2-longitudinal)**2>rad**2*n2
        assert off>rad and side**2<(off-rad)**2*n2
        if ang!=None:
            for z in [k]+([160] if k in (157,158) else []):
                assert dot(d,U[z])>0
                assert dot(V(d),U[z])**2<(ang-ang**3/6-F('1e-15'))**2*S*S*n2
        results.append(float(side)/math.sqrt(float(n2)))
    return dict(roles=ids,rails=left+right,span=math.sqrt(float(n2)),inclination_deg=math.degrees(math.atan2(float(-d[1]),float(d[0]))),offsets=results,guard=float(off),radius=float(rad),bearing_range_rad=None if ang==None else float(ang))
def elbow():
    q=F('.246827');c,s=(1-q*q)/(1+q*q),2*q/(1+q*q)
    E=(c,-s);N=V(E)
    assert norm2(E)==1
    spin=F('.002');R=F('.140000001')
    posts={197:post(197,0,3),113:post(113,2,1),195:post(195,0,1)}
    old=[170,169,168,167,174,171]
    for i in old:
        assert dot(E,U[i])>0 and abs(dot(N,U[i]))<(spin-spin**3/6-F('1e-15'))*S
    def bounds(i):
        if i in posts:return posts[i][2:]
        return tuple(v-R for v in ref[i]),tuple(v+R for v in ref[i])
    def dirs(i,j,allow):
        # Exhaust signed separating axes on the shrunken upright supports.
        a,b=bounds(i);l,h=bounds(j);D=list(product(*zip(sub(l,b),sub(h,a))))
        tile=next((k for k in (i,j)if k in posts),None)
        threshold=1 if tile==None else ell[tile]/2+(s+c)/2-spin
        valid=[]
        for tag,n in [('e',E),('n',N),('x',(1,0)),('y',(0,1))]:
            if tile==None and tag in ('x','y'):continue
            loss=spin*max(abs(x)+abs(y)for x,y in D) if tag in ('e','n')else 0
            for sign in (-1,1):
                if max(sign*dot(n,d)for d in D)+loss>=threshold:
                    valid.append(('+' if sign==1 else '-')+tag)
        assert valid and set(valid)<=set(allow),(i,j,valid)
        return valid
    checks=[]
    def requirement(i,j,n,tag):
        flags=dirs(i,j,([tag,'+x']if j==113 else [tag]))
        u,v=[posts[x][0]if x in posts else ref[x]for x in (i,j)]
        Rsum=R*sum(x not in posts for x in (i,j))
        d=sub(v,u)
        assert dot(n,d)>Rsum
        h=F(1,2) if i in posts or j in posts else 1
        floor=h-spin*(abs(dot(V(n),d))+Rsum)
        checks.append(dict(pair=[i,j],signed_normals=flags,if_tilted_min=float(floor)))
        return floor
    epath=[197,170,169,168,167]
    npath=[195,174,171,167]
    a=sum(requirement(i,j,E,'+e')for i,j in zip(epath,epath[1:]))
    b=sum(requirement(i,j,N,'+n')for i,j in zip(npath,npath[1:]))
    rear=requirement(167,113,E,'+e')
    P,Q,Z=[posts[i][0]for i in (197,195,113)]
    Emin=dot(E,P)+a;Nmin=dot(N,Q)+b
    gaps=[Emin+rear-dot(E,Z),c*Emin+s*Nmin+(s+c)/2-spin-Z[0]]
    assert min(gaps)>0
    return dict(roles=epath+npath[:-1]+[113],rails=sum([t[1]for t in posts.values()],[]),links=checks,
        reference_deg=math.degrees(2*math.atan(float(q))),excess_e=float(gaps[0]),excess_x=float(gaps[1]))
def swap():
    # A detached interface diagnostic only. Count all 15 pair gaps, and clashes if reconnected.
    ids=list(range(157,163));P1=P.copy();U1=U.copy()
    for i,dx in zip(ids,[10,9,9,-8,-9,-10]):
        P1[i]=(P[i][0]+dx*S//1000,P[i][1]);U1[i]=U[160 if i<160 else 157]
    v=[(i,j,sat(i,j,P1,U1))for i,j in combinations(ids,2)]
    assert min(gap for i,j,gap in v)>2*S*S//2000
    fixed=[(i,j,sat(i,j,P1,U1))for i in ids for j in range(229)if j not in ids]
    failures=[(i,j,x/(2*S*S))for i,j,x in fixed if x< -2000*S]
    assert failures
    return dict(labels=ids,detached_min_gap=min(x for i,j,x in v)/(2*S*S),
        cross_gap=min(x for i,j,x in v if i in G and j in B)/(2*S*S),reconnected_definite_overlaps=failures)
def proof():
    t0=time.process_time()
    z=survey();w=[cut(g)for g in range(6)]+[elbow()]
    hits=defaultdict(set)
    for k,x in enumerate(w):
        for i in set(x['roles']+sum(x['rails'],[])):hits[i].add(k)
    shared={i:sorted(v)for i,v in hits.items()if len(v)>1}
    counts=Counter(tuple(c)for c in shared.values())
    assert counts==Counter({p:2 for p in combinations(range(7),2)})
    assert set(shared)<=axial
    assert all(len([i for i in row['roles'] if i in XH])==c for row,XH,c in [(v,G,4)for v in w[:6]]+[(w[6],B,6)])
    out=dict(source=SOURCE,survey=z,channels=w,all_required=len(hits),double_roles=shared,detached_transfer=swap())
    print('survey',z);print('spans',[v['span']for v in w[:-1]],'elbow',w[-1]['excess_e'],w[-1]['excess_x'])
    print('participating',len(hits),'double crossings',len(shared),'transfer',out['detached_transfer'])
    print('cpu',time.process_time()-t0)
    return out
if __name__=='__main__':
    dest=Path(sys.argv[1]);f=dest/'receipt.json';s=json.dumps(proof(),sort_keys=True,indent=2)+'\n'
    if '--write'in sys.argv:dest.mkdir(parents=True,exist_ok=True);f.write_text(s)
    else:assert f.read_text()==s

