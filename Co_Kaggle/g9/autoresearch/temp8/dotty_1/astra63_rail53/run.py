"""52 to 53: opposed rail ends. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=7.817875655532302
L=7.7071067811865532
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (52,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(52)
C=7.81787
r=np.sqrt(.5); rot=np.array([[r,r],[r,-r]])
def toUV(z):return (z[:,:2]-C/2)@rot
def raw(v=0,u=0,a=0):
    c,s=np.cos(a),np.sin(a)
    A=np.array([[c,s],[-s,c]])
    U=np.c_[np.arange(-3.5,0),np.zeros(4)]@A+[-u,-v]
    return np.c_[np.r_[U,-U]@rot+C/2,np.full(8,np.pi/4-a)]
def posts(n=7):
    G=np.array([[C-.5-i,.5+j,0.]for b in range(n)for i in range(b+1)for j in [b-i]])
    V=G.copy();V[:,:2]=C-V[:,:2]
    return np.r_[G,V,[[.5,.5,0.],[C-.5,C-.5,0.]]]
P=posts()
def sat(A,B):
    i,j=np.indices((len(A),len(B)))
    return sat_pairs(A,B,i.ravel(),j.ravel()).reshape(len(A),len(B))
def valid(A,H,tol=1.e-10):
    T=cKDTree(A[:,:2]).sparse_distance_matrix(cKDTree(H[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
    g=sat_pairs(A,H,T.row,T.col)
    keep=np.ones(len(A),bool)
    keep[T.row[g<-tol]]=False
    v=verts(A);keep&=np.minimum(v,C-v).min((1,2))>=-tol
    return keep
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
def bend(t,l,s=1):
 t=np.deg2rad(t)
 c,d=np.cos(t),np.sin(t)
 e=np.array([c,-d]);f=np.array([d,c])
 q=-s*f-(l+np.arange(4))[:,None]*e
 uv=np.r_[q,-q,[[0.,0.]]]
 return np.c_[uv@rot+C/2,np.full(9,np.pi/4+t)]
s=(14*np.sqrt(2)-np.sqrt(42))/50
c=2*np.sqrt(2)-7*s
tc=np.rad2deg(np.arcsin(s))
wc=7+(3*r-5*s)/c
I=np.r_[0:10,28:38]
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
def grid(P):
 n=len(P)
 # exact finite SAT using only the menu's registered bearings
 c=np.cos(P[:,2]);s=np.sin(P[:,2]);x,y=P[:,:2].T
 G=[]
 for k in range(0,n,128):
  X,Y=x[k:k+128,None]-x,y[k:k+128,None]-y
  u,v=c[k:k+128,None],s[k:k+128,None]
  H=.5*(1+abs(u*c+v*s)+abs(v*c-u*s))
  ok=np.maximum(np.maximum(abs(u*X+v*Y),abs(-v*X+u*Y)),np.maximum(abs(c*X+s*Y),abs(-s*X+c*Y)))>=H-1.e-10
  G.extend(map(bv,ok))
 return G
def dominate(G):
 keep=[];parent=np.full(len(G),-1)
 for i in sorted(range(len(G)),key=lambda i:-G[i].bit_count()):
  for j in keep:
   if not G[i]&~G[j]:parent[i]=j;break
  else:keep.append(i)
 return keep,parent

angles=np.deg2rad(np.array([0,tc-45,45+tc,tc, -tc,45,-8,8, -36.86989765,36.86989765,60.5]))
def front(H,P=P):
 J=valid(P,H)
 X=compress(np.r_[P[J],menu(H)])
 return X
def asym(t=15.5):
 V=bend(t,.4)
 f=np.deg2rad(t)
 g=sat(P,V).min(1)
 d=(g[15]-g[25])/2
 A=V.copy()
 A[:,:2]-=d*np.array([np.sin(f),np.cos(f)])@rot
 return A,d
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

# Generic SAT cell/graph routines adapted from our earlier local proof.
# No other poses used.
BOX=7.82288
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



def partitions(A):
 xy=A[0];x,y=xy.T
 C0=C/2
 g=np.select([(x<1)&(y<1),(x>6.8)&(y>6.8),(x<2)&(y<4.8),(x>5.85)&(y>3.1),y<C0,y>=C0],[0,1,2,3,4,5],-1)
 return g

out=Path(__file__).parent
def trial(name,T,optional,limit=W):
 H=np.r_[T,P[I]]
 Z=front(H,np.r_[P,optional])
 G=grid(Z);K,parent=dominate(G)
 assert all(not G[i]&~G[t]for i,t in enumerate(parent) if t!=-1)
 J,nodes=best(graph(Z[K]))
 assert nodes<30000
 U=Z[np.array(K)[J]]
 X=np.r_[H,U]
 rec=audit(out/name,X,limit)
 g=sat(P,T).min(1)
 rec.update(nodes=nodes,host=len(H),generated=len(Z),reduced=len(K),
   jobs=len(U),off_axis_returns=int((abs(U[:,2])>.01).sum()),
   shoulder_gaps=g[[15,25,43,53]].tolist(),
   bridge_in_inventory=bool(np.min(np.linalg.norm(X-optional,axis=1))<1e-10))
 print(name,len(X),rec['upright'],'upright',rec['v20']['side'])
 return rec,X

def proof(H,parts,tests):
 # Allow independent motion and bearing spin of every anchor. Use a
 # subset of each anchor with fixed center/bearing for exclusions.
 hs=.49
 assert hs*(1+np.deg2rad(.4))+.0045*np.sqrt(2)<.5
 k,na=(32,64)if parts else(16,48)
 Z=cover(np.c_[H,np.zeros((len(H),2))],k,na,Hs=hs)
 sectors=partitions(Z) if parts else np.zeros(len(Z[0]),int)
 labels=np.full(len(Z[0]),-1,int);res=[];total=0
 for i in np.unique(sectors):
    m=sectors==i
    D=[d[m]if j<3 else d for j,d in enumerate(Z)]
    e=joint(*D,k)
    E,lab,trace,piv=color(e)
    for j in range(len(E)):
        ids=np.flatnonzero(lab==j)
        assert not e[np.ix_(ids,ids)].any()
    labels[m]=total+lab
    total+=len(E)
    res.append(dict(trace=trace,counts=np.bincount(lab).tolist()))
 assert (labels>=0).all() and total==(22 if parts else 24)
 lookup={tuple(z):j for j,z in enumerate(np.floor(Z[0]*k).astype(int))}
 witness={}
 for name,X in tests.items():
    host=X[:len(H)]
    assert np.max(abs(host[:,:2]-H[:,:2]))<.0045
    assert np.max(abs(host[:,2]-H[:,2]))<np.deg2rad(.4)
    U=X[len(H):]
    x=np.array([lookup[tuple(z)]for z in np.floor(U[:,:2]*k).astype(int)])
    y=np.rint(U[:,2]*na*2/np.pi).astype(int)%na
    assert Z[1][x,y].all()and len(set(labels[x]))==len(x)
    witness[name]=labels[x].tolist()
 assert max(map(len,witness.values()))==total
 print('capacity',len(H),'+',total,[r['trace'][-1]for r in res])
 return dict(k=k,na=na,options=int(Z[1].sum()),upper=total,hosts=len(H),
        coloring=hashlib.sha256(np.c_[np.floor(Z[0]*k),labels].astype('<i4').tobytes()).hexdigest(),
        strip_data=res,witness=witness,box=BOX,dx=.0045,spin_deg=.4)
def main():
 global C,P
 assert abs(verts(q).max()-L)<1e-10
 assert np.max(abs(q[:44,2]))<1e-10
 assert np.max(abs(np.cos(2*q[44:,2])))<1e-10
 V=raw()
 assert np.max(abs((q[44:,:2]-L/2)@rot-np.c_[np.arange(3.5,-4,-1),np.zeros(8)]))<1e-10
 # Independently derive the two original 4-runs, without a new bridge.
 split=q[[51,50,49,48,44,45,46,47]].copy();split[:,:2]+=(C-L)/2;split[:,2]=np.pi/4
 assert np.max(abs(V-split))<1e-10
 wholeH=np.r_[V,P[I]];sharedH=np.r_[bend(tc,.4),P[I]]
 A,d=asym()
 assert abs(C-wc)<.002 and wc<W+.005
 assert abs((7*s+c)-2*np.sqrt(2))<1e-12
 source=audit(out/'source',q)
 records={};X={}
 for name,Y,Z in [('intact',V,A[-1:]),('same_split',split,A[-1:]),
                 ('optional',A[:8],A[-1:]),('linked',A,A[-1:])]:
    records[name],X[name]=trial(name,Y,Z)
 assert records['optional']['bridge_in_inventory']
 # Put the optional bridge back in host order for the guard only.
 opt=X['optional']
 i=np.argmin(np.linalg.norm(opt-A[-1],axis=1))
 X['optional']=np.r_[opt[:8],opt[i:i+1],opt[8:i],opt[i+1:]]
 # Derived crossover is a diagnostic above material, not another score offer.
 target=C
 C=wc;P=posts()
 V=bend(tc,.4)
 assert abs(sat(P,V).min(1)[[15,25,43,53]]).max()<1e-10
 records['crossover'],X['crossover']=trial('crossover',V,V[-1:],C+5e-6)
 C=target;P=posts()
 assert [len(T)for T in X.values()]==[52,52,50,50,51]
 guards={'direct':proof(wholeH,False,{j:X[j] for j in ['intact','same_split']}),
         'relay':proof(sharedH,True,{j:X[j] for j in ['linked','optional','crossover']})}
 data=dict(material=W,nominal=C,pins=pins,source=source,angles=angles.tolist(),phase=.40,
     shoulder_tc=tc,shoulder_wc=wc,rail_t=15.5,delta=d,
     arms=records,guards=guards)
 f=out/'receipt.json'
 f.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n')
 print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':main()

