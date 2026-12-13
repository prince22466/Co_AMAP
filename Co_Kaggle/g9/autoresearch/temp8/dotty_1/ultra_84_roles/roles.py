"""Conservative arbitrary-bearing births in the n84 co-moving material tube."""
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from ..ultra_84_tracking import track
from ..ultra_318.strike import verts,fold
from ..ultra_58_crossweave.receipt import audit as v20_audit
from autoresearch.common.geometry import groups

EPS=1.e-7
L=track.L
def norm(E):return float(np.linalg.norm(E))
def boxes(l,h,step):
    x=np.linspace(l[0],h[0],math.ceil((h[0]-l[0])/step)+1)
    y=np.linspace(l[1],h[1],math.ceil((h[1]-l[1])/step)+1)
    return [[float(a),float(b),float(c),float(d)] for (a,b),(c,d) in itertools.product(zip(x,x[1:]),zip(y,y[1:]))]
def split(B):
    x,y=(B[0]+B[1])*.5,(B[2]+B[3])*.5
    return [[a,b,c,d] for (a,b),(c,d) in itertools.product(((B[0],x),(x,B[1])),((B[2],y),(y,B[3])))]
def separate_pair(A,B):
    h=max(abs(A[0]-B[1]),abs(A[1]-B[0]));v=max(abs(A[2]-B[3]),abs(A[3]-B[2]))
    return h*h+v*v<(1-2*EPS)**2
def rigid_shelf(P,d,q,tilt=False):
    # conservative empty-component strip lengths after shared translation
    a,b=q
    return max(0,math.floor(min(L,d-P,d+b,L-P-a)+EPS))
def packet(P,cut,axis):
    x0,x1,y0,y1=P
    if axis:x0,x1,y0,y1=y0,y1,x0,x1
    d=max(abs(cut-x0),abs(cut-x1));r=.5-EPS
    if d>=r:return None
    h=math.sqrt(r*r-d*d);v=y1-h;w=y0+h
    if v>=w:return None
    return v+EPS,w-EPS
def intervals(a,b,clips):
    p=a;out=[]
    for l,h in sorted(clips):
        l=max(a,l);h=min(b,h)
        if l>=h:continue
        if l>p:out.append((p,l))
        p=max(p,h)
    if p<b:out.append((p,b))
    return out

class Mesh:
    def __init__(self,R,lo,hi,p,q):
        self.lo=lo;self.hi=hi;self.ph=[p,q];self.G=[];self.max=[];self.Z=[]
        for axis,w in enumerate((p,q)):
            Z=w+track.STR*np.arange(9)
            assert all(x>0 for x in Z+lo[axis]) and all(x<L for x in Z+hi[axis])
            assert Z[0]+hi[axis]<1 and L-(Z[-1]+lo[axis])<1
            g=track.segments(R,Z,axis);U=[]
            v=(lo[1-axis],hi[1-axis])
            for i,G in enumerate(g):
                for z,a,b in G:
                    c=rigid_shelf(a,b,v)
                    if c>0:U.append((z,a,b,c,i))
            self.G.append(U);self.max.append(sum(a[3] for a in U));self.Z.append(Z)
    def clips(self,B):
        return [[packet(B,x,i) for x in Z] for i,Z in enumerate(self.Z)]
    def local(self,P,scan_result=False):
        loss=[0,0];H=[];V=[]
        for axis,G in enumerate(self.G):
            q=(self.lo[1-axis],self.hi[1-axis])
            T=[];mask=0;offset=0
            for z,a,b,c,i in G:
                C=[p[axis][i] for p in P if p[axis][i] is not None]
                if not C:J=[(a,b,c)]
                else:
                    J=[(x,y,k) for x,y in intervals(a,b,C) if (k:=rigid_shelf(x,y,q))>0]
                s=min(c,sum(v for x,y,v in J));m=c-s
                if m:mask|=((1<<m)-1)<<offset
                offset+=c
                T.append((z,c,J))
            loss[axis]=mask
            V.append(T)
        caps=[a-b.bit_count() for a,b in zip(self.max,loss)]
        return caps,loss,V
    def flow(self,T):
        # Split nodes retain both individual subsegment and original
        # component caps; exact integer network, no MILP presolve.
        H,V=T
        xgroup=1;ygroup=1+len(H)
        X=[(i,z,a,b,c) for i,(z,k,U) in enumerate(H) for a,b,c in U]
        Y=[(j,z,a,b,c) for j,(z,k,U) in enumerate(V) for a,b,c in U]
        xx=ygroup+len(V); yy=xx+len(X); end=yy+len(Y)
        C=np.zeros((end+1,end+1),np.int32)
        for i,(z,k,U) in enumerate(H):C[0,xgroup+i]=k
        for j,(z,k,U) in enumerate(V):C[ygroup+j,end]=k
        for i,(h,x,a,b,k) in enumerate(X):
            C[xgroup+h,xx+i]=k
            for j,(v,y,l,r,m) in enumerate(Y):
                if a-EPS<=y<=b+EPS and l-EPS<=x<=r+EPS:C[xx+i,yy+j]=1
        for j,(v,y,l,r,m) in enumerate(Y):C[yy+j,ygroup+v]=m
        return int(maximum_flow(csr_array(C),0,end).flow_value)

class Old:
    def __init__(self,R):
        self.P=R[:,:2];self.A=R[:,4];self.K=R[:,2:4]
        self.U=np.stack((np.cos(self.A),np.sin(self.A)),axis=1)
        self.V=np.stack((-self.U[:,1],self.U[:,0]),axis=1)
    def blocked(self,B):
        x0,x1,y0,y1=B
        D=np.array([(x0,y0),(x0,y1),(x1,y0),(x1,y1)])[:,None,:]-self.P[None,:,:]
        U=np.maximum(abs(np.einsum('bia,ia->bi',D,self.U))-self.K[:,0],0.)
        V=np.maximum(abs(np.einsum('bia,ia->bi',D,self.V))-self.K[:,1],0.)
        v=np.max(U*U+V*V,axis=0)
        return bool(np.min(v)<(.5-2*EPS)**2)
def angle_rect(B,a,h):
    cx=(B[0]+B[1])*.5;cy=(B[2]+B[3])*.5
    er=norm(((B[1]-B[0])*.5,(B[3]-B[2])*.5))+math.sqrt(.5)*h+2*EPS
    return np.array([cx,cy,.5-er,.5-er,a])
def shape_overlap(R,P):
    disp=R[:,:2]-P[:2]
    A=R[:,4];b=P[4]
    rr=np.stack((np.cos(A),np.sin(A)),axis=1)
    ss=np.stack((-rr[:,1],rr[:,0]),axis=1)
    u=np.array([math.cos(b),math.sin(b)]);v=np.array([-u[1],u[0]])
    c=abs(np.cos(A-b));s=abs(np.sin(A-b));d=c+s
    x=(abs((disp*rr).sum(axis=1))<R[:,2]+P[2]*d-2*EPS)
    y=(abs((disp*ss).sum(axis=1))<R[:,3]+P[2]*d-2*EPS)
    z=(abs(disp@u)<P[2]+R[:,2]*c+R[:,3]*s-2*EPS)
    w=(abs(disp@v)<P[2]+R[:,2]*s+R[:,3]*c-2*EPS)
    return bool(np.any(x&y&z&w))
def richer(m,B,R):
    C=m.clips(B)
    for axis,Z in enumerate(m.Z):
        S=track.segments(R,Z,axis)
        for i,G in enumerate(S):
            if len(G)!=2:continue
            u,v=G[0][2],G[1][1]
            if u>=v:continue
            a=C[axis][i]
            C[axis][i]=(u,v) if a is None else (min(u,a[0]),max(v,a[1]))
    return C
def angle_gate(singles,R,M):
    A=collections.Counter();h=math.pi/48;remain=[];Bset=[]
    Q=collections.deque((B,(i+.5)*2*h,h,0) for B in singles for i in range(12))
    max_fold=0.
    while Q:
        B,a,t,d=Q.popleft();q=angle_rect(B,a,t);A['cases']+=1
        if shape_overlap(R,q):A['old_overlap']+=1;continue
        ok=True
        for j,m in enumerate(M):
            C=richer(m,B,q[None,:]);U,S,V=m.local([C])
            if min(U)<46 or (j<2 and m.flow(V)<46):
                A['birth_tax']+=1;ok=False;break
        if not ok:continue
        if d<2:
            A['refined']+=1
            Q.extend((Z,b,t/2,d+1) for Z in split(B) for b in (a-t/2,a+t/2))
        else:
            A['unresolved']+=1;Bset.append(B)
            w=min(math.pi/4, min(a,math.pi/2-a)+t)
            max_fold=max(max_fold,w)
            if len(remain)<40:remain.append((B,a,t))
    return dict(counts=dict(A),examples=remain,unresolved_center_boxes=len(set(tuple(b) for b in Bset)),
                max_folded_angle_deg_unresolved=float(math.degrees(max_fold)))

def signatures(keep,M):
    G=collections.defaultdict(list)
    for B,W,c in keep:
        key=tuple(tuple(s) for p,s,d in W)
        G[key].append(B)
    hull=lambda S:[min(b[i] for b in S) if i%2==0 else max(b[i] for b in S) for i in range(4)]
    T=[(K,U,hull(U)) for K,U in G.items()]
    caps=[z.max for z in M]
    H=collections.Counter();best={}
    for i,(S,A1,A) in enumerate(T):
        for j in range(i,len(T)):
            R,B1,B=T[j]
            n=len(A1)*(len(A1)+1)//2 if i==j else len(A1)*len(B1)
            H['group_pairs']+=1;H['represented_pairs']+=n
            if separate_pair(A,B):H['entire_hull_overlap']+=n;continue
            if any(min(c-(s|t).bit_count() for c,s,t in zip(k,x,y))<45 for k,x,y in zip(caps,S,R)):
                H['saturated_compartment_tax']+=n;continue
            H['remaining_relaxed_pairs']+=n
            if not best:
                for u in range(len(A1)):
                    for v in range(len(B1)):
                        if not separate_pair(A1[u],B1[v]):
                            best=dict(A=A1[u],B=B1[v]);break
                    if best:break
    return dict(signatures=len(T),counts=dict(H),pair_example=best)

def closed_mesh(R,lo,hi,p,q):
    near=[Mesh(R,lo,hi,p,q)]
    A=track.Atlas(R,0);B=track.Atlas(R,1)
    X=A.best(lo[0],hi[0],lo[1],hi[1],4)
    Y=B.best(lo[1],hi[1],lo[0],hi[0],4)
    for _,a,_ in X[:3]:
        for _,b,_ in Y[:3]:
            if (a,b)==(p,q):continue
            u=Mesh(R,lo,hi,a,b)
            if max(u.max)<=49 or min(u.max)<=46:near.append(u)
    for a,b in [(1-hi[0]-1.e-6,q),(p,1-hi[1]-1.e-6),(1-hi[0]-1.e-6,1-hi[1]-1.e-6)]:
        u=Mesh(R,lo,hi,a,b)
        if max(u.max)<=51:near.append(u)
    return near


def screen(R,chart):
    lo,hi=chart['lo'],chart['hi'];p,q,_=chart['chosen']
    # Shared-wall feasibility relaxed in each axis, universal for any angle.
    a=[.5-hi[0]-EPS,.5-hi[1]-EPS];b=[L-.5-lo[0]+EPS,L-.5-lo[1]+EPS]
    O=Old(R);M=closed_mesh(R,lo,hi,p,q)
    def classify(B,allow):
        if O.blocked(B):return 2,None
        W=[]
        for j,u in enumerate(M):
            C=u.clips(B);K,S,V=u.local([C])
            c=min(K)
            if c<45:return 3,None
            if allow and c>=46 and (j<2):c=min(c,u.flow(V))
            if c<45:return 4,None
            W.append((C,S,c))
        return 0,W
    Q=collections.deque((B,0) for B in boxes(a,b,.16));D=collections.Counter();keep=[]
    # Complete centre cover to resolution .04 in survivors. A box
    # rejected before refinement remains a safe outer negative.
    while Q:
        B,k=Q.popleft();s,w=classify(B,k==2)
        if s:D[f'eliminated_{s}']+=1;continue
        if k<2:
            Q.extend((F,k+1) for F in split(B));D['subdivided']+=1
        else:
            c=min(T[2] for T in w)
            D['one'+str(c)]+=1;keep.append((B,w,c))
    D['leaf_total']=sum(v for k,v in D.items() if k!='subdivided')
    singles=[B for B,W,c in keep if c>=46]
    if len(keep)>2800:
        return dict(disk_pose_cells=dict(D),cap_meshes=[(x.ph,x.max) for x in M],single_unresolved=len(singles),
                    pair_eligible=len(keep),survivor_examples=singles[:20],
                    single_angle_refinement=angle_gate(singles,R,M),
                    two_group_gate=signatures(keep,M))
    N=collections.Counter();un=[]
    for i,(A,H,ca) in enumerate(keep):
        for j in range(i,len(keep)):
            B,O,cb=keep[j];N['pairs']+=1
            if separate_pair(A,B):N['disk_pair_overlap']+=1;continue
            ok=True
            for u,(_,S,ca1),(_,T,cb1) in zip(M,H,O):
                if min(ca1,cb1,min(k-(s|t).bit_count() for k,s,t in zip(u.max,S,T)))<45:
                    N['union_tax']+=1;ok=False;break
            if not ok:continue
            for k,(u,(x,_,_),(y,_,_)) in enumerate(zip(M,H,O)):
                c,_,V=u.local([x,y])
                if min(c)<45:
                    N['merged_tax']+=1;ok=False;break
                if k<3 and u.flow(V)<45:
                    N['pair_flow']+=1;ok=False;break
            if ok:
                N['survives_relaxation']+=1
                if len(un)<40:un.append((A,B))
    assert N['pairs']==sum(v for k,v in N.items() if k!='pairs')
    return dict(disk_pose_cells=dict(D),cap_meshes=[(x.ph,x.max) for x in M],single_unresolved=len(singles),
                survivor_examples=singles[:40],pair_counts=dict(N),pair_examples=un,pair_eligible=len(keep))
def control(d0):
    J=json.loads((d0/'report.json').read_text());o=J['certified_control'];p=d0/'control'/o['file']
    A=v20_audit(p,o['bound']);assert A['n']==84
    P=np.asarray(next(x for n,x in groups(p) if n==84),float)
    v=verts(P).reshape(-1,2);P[:,:2]-=v.min(axis=0)-2.e-8
    global L
    z=L;L=max(np.ptp(v,axis=0))+4.e-8
    try:
        use=fold(P[:,2])>.25;G=P[use];S=P[~use]
        R=np.c_[G[:,:2],np.full((len(G),2),.5-2.e-7),G[:,2]]
        m=Mesh(R,(0.,0.),(0.,0.),.91,.91)
        s=[]
        # Reclassify two real incumbent tiles as arbitrary-bearing
        # entrant roles. Actual physical count stays 84.
        for n in (1,2):
            B=[[p[0],p[0],p[1],p[1]] for p in S[:n]]
            C=[m.clips(b) for b in B];U,_,K=m.local(C)
            z1=m.flow(K)
            assert min(min(U),z1)>=47-n
            s.append(dict(roles=n,known_uprights=47-n,upper=list(U),flow=z1))
        return dict(fixture=A,roles_relabel=s)
    finally:L=z
def physical_wall(chart,G,col):
    # These are necessary ranges for the old material's actual walls,
    # even with the most favorable orientation and tangential swing.
    dx=np.deg2rad(.05);a=G[:,2]
    h=np.minimum((abs(np.cos(a-dx))+abs(np.sin(a-dx)))*.5,
                 (abs(np.cos(a+dx))+abs(np.sin(a+dx)))*.5)-3*EPS
    # None of the enrolled 28–29-degree tilts can cross a sign change.
    assert np.min(fold(a))>dx
    t=np.isin(col,[1,6,10])[:,None]*abs(track.W)[None,:]*.045+.0004
    lo=np.maximum(chart['lo'],np.max(h[:,None]-G[:,:2]-t,axis=0))
    hi=np.minimum(chart['hi'],np.min(L-h[:,None]-G[:,:2]+t,axis=0))
    return dict(chart,lo=lo.tolist(),hi=hi.tolist())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);o=p.parse_args();d=o.d
    b=(Path(__file__).parent.parent/'ultra_84_tracking')
    J=json.loads((b/'report.json').read_text());a=json.loads((b/'audit.json').read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert a['primary_sha']==sha(b/'report.json') and sha('submission_13.csv')==track.BASE
    R0=J['families'][-1];assert R0['name']=='near_independent_three_columns'
    C=dict(owned_tracking_sha=sha(b/'report.json'),owned_tracking_audit_sha=sha(b/'audit.json'),
           tested=[],actual=(control(b)))
    R=np.array(R0['inner'])
    _,_,G,col,_=track.band()
    for i,a0 in enumerate(R0['closed']):
        if a0['cap']<45:C['tested'].append(dict(i=i,ignored_births_cap=a0['cap']));continue
        r=physical_wall(a0,G,col)
        if any(a>b for a,b in zip(r['lo'],r['hi'])):C['tested'].append(dict(i=i,infeasible_wall=True));continue
        y=screen(R,r);C['tested'].append(dict(i=i,chart=r,**y))
        print(i, y['disk_pose_cells'],y.get('single_angle_refinement',{}).get('counts',{}),
              y.get('single_angle_refinement',{}).get('max_folded_angle_deg_unresolved'),
              y.get('two_group_gate',{}).get('counts',{}),flush=True)
        (d/'roles.json').write_text(json.dumps(C,indent=2)+'\n')
    (d/'roles.json').write_text(json.dumps(C,indent=2)+'\n')
if __name__=='__main__':main()
