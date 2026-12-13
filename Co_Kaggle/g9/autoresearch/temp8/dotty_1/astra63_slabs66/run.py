"""65 to 66: two mobile slabs of unit squares. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=8.651854249492387
L=8.535533905932745
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (65,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(65)
C=8.651848
R=np.sqrt(.5)
rot=np.array([[R,R],[R,-R]])
centers=np.array([[-1.,0.],[1.5,0.]])
sizes=np.array([[1.5,2.5],[1.,2.5]])
def rawslab(P):
    S=[]
    for (a,b,t),(u,v),(du,dv) in zip(P,centers,sizes):
        A=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
        Z=np.array([(i,j)for i in np.arange(.5-du,du)for j in np.arange(.5-dv,dv)])
        S.append(np.c_[(Z@A+[u+a,v+b])@rot+C/2,np.full(len(Z),np.pi/4-t)])
    return np.vstack(S)
def posts(extra=0):
    return np.array([[(.5+i if sx>0 else C-.5-i),(.5+j if sy>0 else C-.5-j),0]
          for sx,sy in [(1,1),(-1,-1),(-1,1),(1,-1)]
          for k in range(min(7,4+extra))for i in range(k+1)for j in [k-i]if i<=4 and j<=4])
def sat(A,B):
    i,j=np.indices((len(A),len(B)))
    return sat_pairs(A,B,i.ravel(),j.ravel()).reshape(len(A),len(B))
P=posts(2)
def clean(T):return np.where(sat(T,P).min(axis=0)>-1e-8)[0]
Vq=(C-5)*R
b=Vq-R
Q=np.array([[C-2.5,2.5,0.]])
def ab(tt,da,db):
    a,d=np.deg2rad(tt)
    va=b-2.5/np.cos(a)-(1-da)*np.tan(a)
    vb=b+1.5+db-3.5*np.cos(d)-1.5*np.sin(d)
    return np.array([[da,va,a],[db,vb,d]])
angles=np.deg2rad(np.array([0,44.2,45.4,45,10,-10,np.rad2deg(np.arctan(.75)),-np.rad2deg(np.arctan(.75)),np.rad2deg(np.arctan(.5)),-np.rad2deg(np.arctan(.5))]))
notch=ab((.8,-.4),-.04,.05)
neutral=notch.copy()
neutral[:,1]=0
whole=np.zeros((2,3))
wholeQ=whole.copy();wholeQ[:,1]=b-2.5
arms={'intact':whole,'straight':neutral,'intact_Q':wholeQ,'linked':notch}
corners=np.array([19*r+j for r in range(4) for j in range(6)])
def valid(A,H,tol=1.e-10):
    T=cKDTree(A[:,:2]).sparse_distance_matrix(cKDTree(H[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
    g=sat_pairs(A,H,T.row,T.col)
    keep=np.ones(len(A),bool)
    keep[T.row[g<-tol]]=False
    v=verts(A);keep&=np.minimum(v,C-v).min((1,2))>=-tol
    return keep
def cross(A,B,same=False):
 # n.x=h equations. one hit from each old support line set.
 n,h,i=A;m,k,j=B
 p,r=np.nonzero(abs(n[:,0,None]*m[:,1]-n[:,1,None]*m[:,0])>1.e-6)
 if same:
  z=p<r;p=p[z];r=r[z]
 det=n[p,0]*m[r,1]-n[p,1]*m[r,0]
 x=(h[p]*m[r,1]-n[p,1]*k[r])/det
 y=(n[p,0]*k[r]-h[p]*m[r,0])/det
 ok=(x>=.499999)&(x<=C-.499999)&(y>=.499999)&(y<=C-.499999)
 return x[ok],y[ok],i[p[ok]],j[r[ok]]
def normals(H,t,wall=True):
 a=H[:,2]
 u=np.c_[a,a+np.pi/2,np.full(len(a),t),np.full(len(a),t+np.pi/2)]
 u=np.c_[u,u+np.pi].ravel()
 n=np.c_[np.cos(u),np.sin(u)]
 i=np.arange(len(H)).repeat(8)
 h=np.einsum('ij,ij->i',H[i,:2],n)+.5*(1+np.abs(np.cos(a[i]-t))+np.abs(np.sin(a[i]-t)))
 if wall:
  n=np.r_[n,[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]];h=np.r_[h,.5*(abs(np.cos(t))+abs(np.sin(t)))-np.array([0,0,C,C])];i=np.r_[i,[-1]*4]
 return n,h,i
def compress(X):
 return X[np.sort(np.unique(np.round(X,9),axis=0,return_index=True)[1])]
def menu(H,R=None):
 I=np.arange(len(H))
 A=H[I];B=A if R is None else R
 U=[]
 for t in angles:
  x,y,i,j=cross(normals(A,t),normals(B,t,R is None),R is None)
  P=np.c_[x,y,np.full(len(x),t)]
  ok=np.ones(len(P),bool)
  for G,r in ((A,i),(B,j)):
   mask=np.flatnonzero(r>=0)
   sat=sat_pairs(P,G,mask,r[mask])
   ok[mask]&=abs(sat)<1.e-9
  P=compress(P[ok])
  U.append(P[valid(P,H)])
 return np.vstack(U)
def graph(P):
 T=cKDTree(P[:,:2])
 bad=np.zeros((len(P),len(P)),bool)
 for k in range(0,len(P),128):
  U=cKDTree(P[k:k+128,:2]).sparse_distance_matrix(T,1.415,output_type='coo_matrix')
  i,j=U.row+k,U.col
  m=i<j;i=i[m];j=j[m]
  e=sat_pairs(P,P,i,j)<-1.e-10
  i=i[e];j=j[e]
  bad[i,j]=bad[j,i]=True
 return bad
def bits(v):
 while v:
  x=v&-v
  yield x.bit_length()-1
  v-=x
def bv(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def best(B,cap=30000):
 n=len(B);G=~B.copy();np.fill_diagonal(G,False)
 order=np.argsort(G.sum(1),kind='stable')
 G=[bv(w)for w in G[np.ix_(order,order)]]
 best=[];nodes=0
 def rec(P,t):
  nonlocal nodes,best
  nodes+=1
  if nodes>cap:return
  rem=P;C=[]
  while rem:
   Q=rem;col=0
   while Q:
    x=Q&-Q;v=x.bit_length()-1
    Q&=~G[v];Q^=x;rem^=x;col|=x
   C.append(col)
  while C and len(t)+len(C)>len(best):
   for j in bits(C.pop()):
    if len(t)+1>len(best):best=t+[j]
    if P&G[j]:rec(P&G[j],t+[j])
    P^=1<<j
 rec((1<<n)-1,[])
 return order[best],nodes
def dominate(G):
 keep=[];parent=np.full(len(G),-1)
 for i in sorted(range(len(G)),key=lambda i:-G[i].bit_count()):
  for j in keep:
   if not G[i]&~G[j]:parent[i]=j;break
  else:keep.append(i)
 return keep,parent
def audit(out,X,W=W):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))

# Open-neighborhood reduction adapted from our n69 local check. No positions reused.
def cells(H,N,Hs=.5):
    # The complete square, with final cells rounded out at upper/right walls.
    m=int(np.ceil(BOX*N));d=.5*np.sqrt(2)/N
    p=(np.arange(m)+.5)/N
    wy=np.minimum(p,BOX-p)
    clear=np.minimum(wy[None,:],wy[:,None])>=.5-d-1e-8
    for x,y,a,hx,hy in H:
        i=np.where(abs(x-p)<=1.6)[0]
        j=np.where(abs(y-p)<=1.4)[0]
        dx=p[i,None]-x;dy=p[None,j]-y
        def bound(nx,ny):
            h=dx*nx+dy*ny
            return abs(h)+hx*abs(nx)+hy*abs(ny)-Hs
        u=bound(np.cos(a),np.sin(a));v=bound(-np.sin(a),np.cos(a))
        sl=np.ix_(i,j)
        clear[sl]&=np.maximum(u,0)**2+np.maximum(v,0)**2>=(.5-d-1e-8)**2
    return clear

def cover(H,N=40,NA=64,points=None,mask=None,Hs=.5):
    xy=(np.argwhere(cells(H,N,Hs))+.5)/N if points is None else points
    t=np.arange(NA)*np.pi/(2*NA)
    a=np.pi/(4*NA);p=1/(np.cos(a)+np.sin(a))-1e-8
    c=np.cos(t);s=np.sin(t)
    h=c+s
    active=2*np.minimum(xy,BOX-xy).min(1)[:,None]+1/N>=p*h-1e-8
    for X in H:
        r=X[2];cr=np.cos(r);sr=np.sin(r)
        I=np.flatnonzero((abs(xy[:,0]-X[0])<1.42)&(abs(xy[:,1]-X[1])<1.42))
        if not len(I):continue
        d=xy[I]-X[:2];x=d[:,0,None];y=d[:,1,None]
        q=abs(np.cos(r-t))+abs(np.sin(r-t))
        def upper(nx,ny):
            v=x*nx+y*ny
            return abs(v)+X[3]*abs(nx)+X[4]*abs(ny)
        uv=np.maximum(upper(c,s),upper(-s,c))+h*(.5/N)-.5*p-Hs*q
        ab=np.maximum(upper(cr,sr),upper(-sr,cr))+(abs(cr)+abs(sr))*(.5/N)-Hs-.5*p*q
        active[I]&=np.maximum(uv,ab)>=-1e-8
    if mask is not None:active&=mask
    keep=active.any(1);xy=xy[keep];active=active[keep]
    if mask is not None:return xy,active,None,p,c,s,h,keep
    Q=abs(np.cos(t[:,None]-t[None,:]))+abs(np.sin(t[:,None]-t[None,:]))
    gap=np.array([np.min(Q[q],axis=0) for q in active])
    return xy,active,gap,p,c,s,h
def joint(xy,active,gap,p,c,s,h,N=40):
    edge=np.zeros((len(xy),len(xy)),bool)
    for i in range(0,len(xy),64):
        x=xy[i:i+64,None,0]-xy[None,:,0];y=xy[i:i+64,None,1]-xy[None,:,1]
        m=(abs(x)+1/N)**2+(abs(y)+1/N)**2
        e=m>=2-1e-8
        j,k=np.where((m>=1.-1e-8)&~e)
        for start in range(0,len(j),4000):
            u,v=j[start:start+4000],k[start:start+4000]
            x1=x[u,v,None];y1=y[u,v,None]
            dot=np.maximum(abs(x1*c+y1*s),abs(x1*s-y1*c))+h/N
            e[u,v]=np.any((dot>=.5*p*(1+gap[v])-1e-8)&active[u+i],axis=1)
        edge[i:i+64]=e
    edge|=edge.T
    return edge

def color(edge):
    # If N(i) subset N(j), map i to j. Neighborhoods are open,
    # hence this preserves every edge; there is no edge i-j.
    assert not edge.diagonal().any() and np.array_equal(edge,edge.T)
    piv=np.arange(len(edge))
    representative=piv.copy()
    E=edge;trace=[len(E)]
    while True:
        adj=[int.from_bytes(bytes(z),'little') for z in np.packbits(E,bitorder='little',axis=1)]
        keep=[];mapping=np.empty(len(E),int)
        for i in np.argsort(-E.sum(1),kind='stable'):
            a=adj[i]
            target=next((k for k,j in enumerate(keep) if (a|adj[j])==adj[j]),None)
            if target is None:
                target=len(keep);keep.append(i)
            mapping[i]=target
        if len(keep)==len(E):break
        E=E[keep,:][:,keep];piv=piv[keep];trace.append(len(E))
        representative=mapping[representative]
    return E,representative,trace,piv



BOX=8.65686
def linearm(w,step,v,vstep):
    U=notch.copy()
    U[:,1]=[w,v]
    H=np.r_[rawslab(U),P[corners]]
    MX=np.abs(np.repeat([step,vstep],[15,10]))*R
    B=np.r_[MX,np.zeros(len(corners))]
    return np.c_[H,B,B]
root=Path(__file__).parent
def screen(H,k=16,na=32,occupants=None):
    assert .49*(1+np.deg2rad(.4))+.004*np.sqrt(2)<.5
    A=cover(H,k,na,Hs=.49)
    if len(A[0])>3300:
        assert occupants is None
        return None
    e=joint(*A,k)
    E,lab,trace,piv=color(e)
    # Check every original edge, even if a reduction was used.
    for i in range(len(E)):
        part=np.flatnonzero(lab==i)
        assert not e[np.ix_(part,part)].any()
    cert=dict(k=k,na=na,options=int(A[1].sum()),upper=len(E),trace=trace,
              coloring=hashlib.sha256(np.c_[np.floor(A[0]*k),lab].astype('<i4').tobytes()).hexdigest())
    if occupants is not None:
        m={tuple(q):i for i,q in enumerate(np.floor(A[0]*k).astype(int))}
        def check(X):
            x=np.array([m[tuple(z)]for z in np.floor(X[:,:2]*k).astype(int)])
            y=np.rint(X[:,2]*na*2/np.pi).astype(int)%na
            assert A[1][x,y].all()and len(set(lab[x]))==len(x)==len(E)
            return lab[x].tolist()
        cert['matching_classes']={key:check(X)for key,X in occupants.items()}
    return cert

def sweep():
    # 7 x 7 boxes; only inconclusive cells split.
    proof=[]
    def visit(a,m,b,n,d=0):
        k,s=[(16,32),(20,48),(24,48),(32,64),(48,96)][d]
        z=screen(linearm(-a,m,-b,n),k,s)
        if z and z['upper']<=16:
            z.update(box=[a,m,b,n],depth=d);proof.append(z);return
        assert d<4
        for sign in (-1,1):
            if d%2==0:visit(a+sign*m/2,m/2,b,n,d+1)
            else:visit(a,m,b+sign*n/2,n/2,d+1)
    for i in range(7):
        for j in range(7):
            visit((i+.5)/10,.05,(j+.5)/10,.05)
    assert abs(sum(4*z['box'][1]*z['box'][3]for z in proof)-.49)<1e-9
    return proof
def experiment(tag,t):
    T=rawslab(t); H=np.r_[T,P[corners]]
    assert valid(P[corners],T).all()
    # Q either held as a two-notch charge, or impossible against nominal cores.
    held=bool(valid(Q,H)[0])
    qgap=[float(sat(Q,J).min()) for J in (T[:15],T[15:])]
    if tag=='linked':assert held and max(abs(r)for r in qgap)<1e-12
    F=Q if held else np.empty((0,3))
    J=clean(T)
    bad=[(int(J[i]),int(J[j]),float(g))for i,j in zip(*np.where(np.triu(graph(P[J]),1)))
         for g in [sat(P[J[i:i+1]],P[J[j:j+1]])[0,0]]]
    original=np.arange(76);old=original[original%19<10]
    geo=dict(tag=tag,dUVtheta=t.tolist(),host=len(H),Q=Q[0].tolist(),Q_paid=held,
             Q_gaps=qgap,seam=float(sat(T[:15],T[15:]).min()),
             post_candidates=J.tolist(),post_conflicts=bad,
             exposed=np.setdiff1d(J,old).tolist(),lost=np.setdiff1d(old,J).tolist())
    U=P[valid(P,np.r_[H,F])]
    ids,nodes=best(graph(U));assert nodes<30000
    axial=np.r_[F,U[ids]]
    A=compress(np.r_[P[valid(P,H)],menu(H)])
    if held:A=A[valid(A,F)]
    B=graph(A)
    # Same one-pass menu in all arms. Record if a tilted substitution can
    # actually retain the same inventory (at no expense of a different unit).
    offered=np.flatnonzero(abs(A[:,2])>.01)
    X={'axial':axial}
    count=0
    for ix in offered[np.argsort(-abs(A[offered,2]),kind='stable')]:
        I=np.where(~B[ix] & (np.arange(len(A))!=ix))[0]
        sub=B[np.ix_(I,I)].copy();np.fill_diagonal(sub,True)
        K,_=dominate(list(map(bv,~sub)))
        I=I[K]
        M,nd=best(B[np.ix_(I,I)])
        count+=1
        assert nd<30000 and len(F)+1+len(M)<=len(axial)
        if len(F)+1+len(M)==len(axial):
            X['mixed']=np.r_[F,A[[ix]],A[I[M]]]
            break
    cert=screen(np.c_[H,np.zeros((len(H),2))],occupants=X)
    actual={k:audit(root/(tag+'_'+k),np.r_[H,Z])for k,Z in X.items()}
    geo.update(pool=len(A),raw_tilt_choices=len(offered),tested=count,
               paid_ids=[int(np.where((P==r).all(1))[0][0])for r in axial],
               free_any_angle=cert,physical=actual)
    print(tag, 'individually legal',len(J), 'retained',49+len(axial),
        'arbitrary cap',49+cert['upper'], 'mixed',len(X)>1)
    return geo
def main():
    raw=np.r_[rawslab(whole),P[np.arange(76)%19<10]]
    assert len(raw)==65 and abs(verts(q).max()-L)<1e-10
    q0=q.copy()
    q0[:40,:2]+=(C-L)*(q0[:40,:2]>L/2)
    q0[40:,:2]+=(C-L)/2
    assert cKDTree(raw[:,:2]).query(q0[:,:2])[0].max()<1e-10
    assert np.abs(np.sin(2*q[:40,2])).max()<1e-10 and np.abs(np.cos(2*q[40:,2])).max()<1e-10
    data=dict(pins=pins,L=L,C=C,W=W,
        source=audit(root/'source',q),corner_posts=corners.tolist(),
        angles=angles.tolist(),arms={k:experiment(k,v)for k,v in arms.items()},
        continuum=sweep(),scope=dict(BOX=BOX,guard_xy=.004,guard_angle_degrees=.4,
        core_half=.49,A_and_B_V_ranges=[-.7,0.]))
    f=root/'receipt.json'
    f.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(len(data['continuum']),'continuous leaves',sha(f),'cpu',process_time()-tick)
if __name__=='__main__':main()

