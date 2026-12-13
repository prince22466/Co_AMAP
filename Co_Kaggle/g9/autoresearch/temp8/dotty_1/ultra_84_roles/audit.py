"""Independent Decimal disk/chord replay and certified integer Hall cuts."""
from collections import Counter,deque
from decimal import Decimal as D,getcontext
from functools import lru_cache
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from ..ultra_84_tracking import audit as low
from ..ultra_58_crossweave.receipt import audit as v20_audit
getcontext().prec=55
H=D('.5');E=D('.0000001');W=low.L;STEP=low.STEP
def check_wall(q,old,tracked,S,G):
    # Independent directional support of admitted old tiles.
    swivel=low.PI/3600+D('1e-14')
    v=low.perp(low.cs(D('.489')))
    members={i for c in tracked['columns'] if c['bin'] in (1,6,10) for i in c['members']}
    l,h=map(low.pt,(old['lo'],old['hi']))
    a,b=map(low.pt,(q['lo'],q['hi']))
    for j in range(2):
        L=l[j];U=h[j]
        for i,(p,n,dp,dq) in G.items():
            ang=S[i][2]
            k=min(sum(map(abs,low.cs(ang-swivel))),sum(map(abs,low.cs(ang+swivel))))/2
            motion=D('.0004')+(D('.045')*abs(v[j]) if i in members else 0)
            L=max(L,k-p[j]-motion)
            U=min(U,W-k-p[j]+motion)
        assert a[j]<=L and U<=b[j],(q,a[j],L,U,b[j])

def boxes(a,b):
    e=low.pt(a);f=low.pt(b);w=D('.16')
    # Exact rational uniform grid using high precision; explicit ends.
    x=[]
    for p,q in zip(e,f):
        k=math.ceil((q-p)/w);u=[(p*(k-i)+q*i)/k for i in range(k+1)]
        assert u[0]==p and u[-1]==q
        x.append(list(zip(u,u[1:])))
    return [(u,v,p,q) for (u,v),(p,q) in itertools.product(*x)]
def subdivide(p):
    x,y,a,b=p;m=(x+y)/2;n=(a+b)/2
    return [(u,v,p,q) for (u,v),(p,q) in itertools.product(((x,m),(m,y)),((a,n),(n,b)))]
def inseparable(A,B):
    return sum(max(abs(A[i]-B[i+1]),abs(A[i+1]-B[i]))**2 for i in (0,2))<(1-2*E)**2
@lru_cache(maxsize=60000)
def radius(a,b,z):
    return ((H-E)**2-max(abs(a-z),abs(b-z))**2).sqrt() if max(abs(a-z),abs(b-z))<H-E else 0
def packet(B,z,i):
    a,b,c,d=B if not i else B[2:]+B[:2]
    h=radius(a,b,z)
    l,u=d-h+E,c+h-E
    if l<u:return l,u
    return None

def count(a,b,q):
    return max(0,math.floor(min(W,b-a,b+q[1],W-a-q[0])))
def cut(a,b,G):
    z=a;T=[]
    for x,y in sorted(G):
        x=max(x,a);y=min(y,b)
        if x>=y:continue
        if x>z:T.append((z,x))
        z=max(z,y)
    if z<b:T.append((z,b))
    return T
class Mesh:
    def __init__(self,R,lo,hi,p,q):
        self.lo=lo;self.hi=hi;self.ph=(p,q);self.G=[];self.total=[];self.Z=[]
        for i,a in enumerate((p,q)):
            Z=[a+STEP*j for j in range(9)]
            assert 0<Z[0]+lo[i] and Z[0]+hi[i]<1 and W-1<Z[-1]+lo[i] and Z[-1]+hi[i]<W
            r=(lo[1-i],hi[1-i]);U=[]
            for j,z in enumerate(Z):
                for _,a,b in low.gap_at(R,z,i):
                    k=count(a,b,r)
                    if k:U.append((z,a,b,k,j))
            self.G.append(U);self.total.append(sum(x[3] for x in U));self.Z.append(Z)
    def clips(self,B):
        return [[packet(B,z,i) for z in Z] for i,Z in enumerate(self.Z)]
    def local(self,P):
        M=[];T=[]
        for i,G in enumerate(self.G):
            r=(self.lo[1-i],self.hi[1-i]);a=0;j=0;U=[]
            for z,l,h,k,u in G:
                C=[p[i][u] for p in P if p[i][u] is not None]
                if C:J=[(b,c,n) for b,c in cut(l,h,C) if (n:=count(b,c,r))]
                else:J=[(l,h,k)]
                d=k-min(k,sum(p[2] for p in J))
                a|=((1<<d)-1)<<j;j+=k
                U.append((z,k,J))
            M.append(a);T.append(U)
        return min(k-s.bit_count() for k,s in zip(self.total,M)),M,T
    def cut_value(self,T):
        H,V=T
        X=[(i,z,a,b,c) for i,(z,k,U) in enumerate(H) for a,b,c in U]
        Y=[(j,z,a,b,c) for j,(z,k,U) in enumerate(V) for a,b,c in U]
        C=[];I=[];J=[]
        def arc(u,v,k):I.append(u);J.append(v);C.append(k)
        gx=1;gy=gx+len(H);sx=gy+len(V);sy=sx+len(X);e=sy+len(Y)
        for i,(z,k,U) in enumerate(H):arc(0,gx+i,k)
        for i,(z,k,U) in enumerate(V):arc(gy+i,e,k)
        for i,(h,x,a,b,k) in enumerate(X):
            arc(gx+h,sx+i,k)
            for j,(v,y,l,r,m) in enumerate(Y):
                if a<=y<=b and l<=x<=r:arc(sx+i,sy+j,1)
        for j,(v,y,l,r,m) in enumerate(Y):arc(sy+j,gy+v,m)
        A=csr_array((np.array(C,dtype=np.int32),(np.array(I),np.array(J))),shape=(e+1,e+1))
        M=maximum_flow(A,0,e);R=A-M.flow;R.eliminate_zeros()
        assert np.min(R.data,initial=0)>=0
        K=set(breadth_first_order(R,0,directed=True,return_predecessors=False))
        assert e not in K and 0 in K
        cap=sum(w for u,v,w in zip(I,J,C) if u in K and v not in K)
        assert cap==M.flow_value
        return cap

def blocked(R,B):
    x,y,u,v=B
    D=tuple(itertools.product((x,y),(u,v)))
    r=(H-2*E)**2
    for p,n,a,b in R:
        s=low.perp(n);valid=True
        for q in D:
            z=low.sub(q,p)
            x=max(0,abs(low.dot(n,z))-a);y=max(0,abs(low.dot(s,z))-b)
            if x*x+y*y>=r:valid=False;break
        if valid:return True
    return False

def chart(R,w):
    lo,hi=map(low.pt,(w['chart']['lo'],w['chart']['hi']))
    l=[H-hi[0]-E,H-hi[1]-E];h=[W-H-lo[0]+E,W-H-lo[1]+E]
    S=[Mesh(R,lo,hi,*low.pt(ab)) for ab,K in w['cap_meshes']]
    def query(B,flow):
        if blocked(R,B):return 2,None
        U=[]
        for j,m in enumerate(S):
            C=m.clips(B);k,z,t=m.local([C])
            if k<45:return 3,None
            if flow and k>=46 and j<2:
                k=min(k,m.cut_value(t))
            if k<45:return 4,None
            U.append((C,z,k))
        return 0,U
    Q=deque((B,0) for B in boxes(l,h));reg=[];H1=Counter()
    while Q:
        B,i=Q.popleft();x,C=query(B,i==2)
        if x:H1['excluded_'+str(x)]+=1;continue
        if i<2:Q.extend((p,i+1) for p in subdivide(B));continue
        assert min(z[2] for z in C)==45,('one_new_role_unresolved',w['i'],B)
        reg.append((B,C));H1['allowed_for_two_only']+=1
    H2=Counter()
    for i,(A,AH) in enumerate(reg):
        for B,J in reg[i:]:
            if inseparable(A,B):H2['incircle_overlap']+=1;continue
            bad=False
            for m,(_,SM,ca),(_,TM,cb) in zip(S,AH,J):
                if min(c-(s|t).bit_count() for c,s,t in zip(m.total,SM,TM))<45:
                    H2['loss_union']+=1;bad=True;break
            if bad:continue
            for j,(m,(X,_,_),(Y,_,_)) in enumerate(zip(S,AH,J)):
                c,_,V=m.local([X,Y])
                if c<45:H2['merged_chord']+=1;bad=True;break
                if j<3 and m.cut_value(V)<45:H2['cut']+=1;bad=True;break
            assert bad,('two_new_roles_unresolved',w['i'],A,B)
    assert sum(H2.values())==len(reg)*(len(reg)+1)//2
    return dict(leaf_cover=dict(H1),pair_certificate=dict(H2))

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('d',type=Path);o=q.parse_args();d=o.d
    b=(Path(__file__).parent.parent/'ultra_84_tracking/report.json');m=d/'roles.json'
    base=json.loads(b.read_text());J=json.loads(m.read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert J['owned_tracking_sha']==sha(b)
    band=base['families'][-1]
    Q,G=low.source();C={x['bin']:x for x in base['columns']};R,_=low.enclosure(band,Q,G,C)
    A=[]
    for j in J['tested']:
        if 'chart' not in j:
            assert j['ignored_births_cap']<45
            A.append(dict(i=j['i'],already_below_45=j['ignored_births_cap']))
            continue
        u=band['closed'][j['i']]
        check_wall(j['chart'],u,base,Q,G)
        t=chart(R,j);A.append(dict(i=j['i'],**t));print(j['i'],t,flush=True)
    F=base['certified_control'];p=b.parent/'control'/F['file']
    check=v20_audit(p,F['bound']);assert check['n']==84 and check['side']==F['side']
    for z in J['actual']['roles_relabel']:assert min(z['upper']+[z['flow']])==z['known_uprights']
    (d/'audit.json').write_text(json.dumps(dict(primary_sha=sha(m),old_sha=sha(b),tested=A,
       exact_control_side=check['side'],actual_count=check['n']),indent=2)+'\n')
if __name__=='__main__':main()
