"""65: split pinwheel. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=8.530533905932745
L=8.535533905932745
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
      'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())

import resource
C=8.530529
def sat(A,B):
    i,j=np.indices((len(A),len(B)))
    return sat_pairs(A,B,i.ravel(),j.ravel()).reshape(len(A),len(B))
def rot(X,k=1):
    return np.c_[X[:,:2]@rotm[k%4],X[:,2]]
rotm=np.array([[[1,0],[0,1]],[[0,1],[-1,0]],[[-1,0],[0,-1]],[[0,-1],[1,0]]])
def fan(X):return np.vstack([rot(X,k)for k in range(4)])
def bank(C,d=3):
    return np.array([[C/2-.5-i,C/2-.5-j,0]for n in range(d) for i in range(n+1) for j in [n-i]])
def key(a=np.pi/4):
    return np.array([[0.,0.,a]])
Z=key()
alpha=np.arctan(.75)
def legal(X,H):
    m=np.minimum(X[:,:2],C/2-abs(X[:,:2])).min(1) >= -1e-10
    m &=(abs(X[:,:2]).max(1)+.5*(abs(np.cos(X[:,2]))+abs(np.sin(X[:,2])))<=C/2+1.e-10)
    m &= sat(X,H).min(1)>=-1.e-10
    m &= sat_pairs(X,rot(X),np.arange(len(X)),np.arange(len(X)))>=-1.e-10
    return m
def bv(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def bits(v):
 while v:
  x=v&-v
  yield x.bit_length()-1
  v-=x
np.set_printoptions(precision=6,suppress=True,linewidth=150)


H=np.r_[Z,fan(bank(C))]
def tooth(r,s,h=1):
 return np.array([[(r+s)*.5,(r-s)*.5,alpha*h]])
R0=.8+np.sqrt(.5)
R1=.5+.8*np.sqrt(.5)
def seed(d,g=1):
 return tooth(min(R0,(R1-d*.1)/.7),d*g,g)
def cross(A,B,same=False):
 # n.x=h equations. one hit from each old support line set.
 n,h,i=A;m,k,j=B
 p,r=np.nonzero(abs(n[:,0,None]*m[:,1]-n[:,1,None]*m[:,0])>1.e-6)
 if same:
  z=p<r;p=p[z];r=r[z]
 det=n[p,0]*m[r,1]-n[p,1]*m[r,0]
 x=(h[p]*m[r,1]-n[p,1]*k[r])/det
 y=(n[p,0]*k[r]-h[p]*m[r,0])/det
 ok=(x>=-1e-10)&(x<=C/2-.499999)&(y>=-1e-10)&(y<=C/2-.499999)
 return x[ok],y[ok],i[p[ok]],j[r[ok]]
def normals(H,t,wall=True):
 a=H[:,2]
 u=np.c_[a,a+np.pi/2,np.full(len(a),t),np.full(len(a),t+np.pi/2)]
 u=np.c_[u,u+np.pi].ravel()
 n=np.c_[np.cos(u),np.sin(u)]
 i=np.arange(len(H)).repeat(8)
 h=np.einsum('ij,ij->i',H[i,:2],n)+.5*(1+np.abs(np.cos(a[i]-t))+np.abs(np.sin(a[i]-t)))
 if wall:
  n=np.r_[n,[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]];h=np.r_[h,.5*(abs(np.cos(t))+abs(np.sin(t)))-np.full(4,C/2)];i=np.r_[i,[-1]*4]
 return n,h,i
def compress(X):
 return X[np.sort(np.unique(np.round(X,9),axis=0,return_index=True)[1])]
def menu(H,angles):
 R=None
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
  U.append(P[legal(P,H)])
 return np.vstack(U)

def spoke(d,phase=0.):
    A=seed(d); B=A+[.8-.6*phase,.6+.8*phase,0]
    return np.vstack([A,B])

def check(X,r=0):
    i,j=np.triu_indices(len(X),1)
    return sat_pairs(X,X,i,j).min()>=-1e-10

def advance(P):
    c=np.cos(P[:,2]);s=np.sin(P[:,2]);h=np.c_[c,s,np.zeros(len(P))]
    j=np.c_[s,-c,np.zeros(len(P))]
    return np.vstack([P+h,P-h,P+j,P-j])
def options(d,t,steps=1):
    AB=spoke(d,t)
    F=np.r_[H,AB]
    P=menu(F,[0.,alpha,-alpha])
    for step in range(steps):
        Q=advance(P)
        P=compress(np.r_[P,Q[legal(Q,F)]])
    return AB,P
def loadout(P,lower=8):
    S=sat(P,P)>-1e-10
    order=np.argsort(S.sum(1),kind='stable')
    U=[bv(v) for v in S[np.ix_(order,order)]]
    hits=[];visits=0
    def best(k,t):
       nonlocal hits,visits
       visits+=1
       b=k;colors=[]
       while b:
           col=0;z=b
           while z:
               i=z&-z;z^=i;z&=~U[i.bit_length()-1];b^=i;col|=i
           colors.append(col)
       while colors and len(colors)+len(t)>=lower:
           z=colors.pop()
           for i in bits(z):
               j=t+[i]
               if len(j)>=lower:hits.append(j)
               if k&U[i]:best(k&U[i],j)
               k^=1<<i
    best((1<<len(U))-1,[])
    return [order[h]for h in hits],visits

def build(S=1):
    for d in np.arange(-4,5)/10:
      for t in np.arange(-2,3)/10:
        A,P=options(d,t,steps=S)
        z,vis=loadout(P,7)
        yield d,t,A,P,z,vis
def costs(P,x=1.5):
    q=np.array([[0.,x],[x,0.]])
    u,v=(q[None,:,:]-P[:,None,:2]).transpose(2,0,1)
    c=np.cos(P[:,2,None]);s=np.sin(P[:,2,None])
    return np.maximum(abs(u*c+v*s),abs(v*c-u*s))<.5-1e-10

def states(data,k,sign=0):
    Y=[];pairs=[]
    for d,w,A,P,z,vis in data:
        tt=[t for t in z if len(t)==k]
        if not tt:continue
        X=P[np.array(tt)]
        t=np.min(X[:,:,2],axis=1)
        if sign==-1:X=X[t<0]
        if sign==1:X=X[t>=0]
        Y.append(np.r_['1',X,np.broadcast_to(A,(len(X),2,3))]);pairs.extend([(d,w)]*len(X))
    return np.vstack(Y),np.array(pairs)
def compress_states(V):
    X=V.reshape((-1,3))
    _,i,j=np.unique(X.round(9),axis=0,return_index=True,return_inverse=True)
    return X[i],j.reshape(V.shape[:2])
def links(U,V):
    A,a=compress_states(U)
    B,b=compress_states(V)
    def loss(A,B):return sat(A,rot(B))< -1e-10
    def join(x):
        forbid=x[a].any(1)
        inds,rev=np.unique(forbid,axis=0,return_inverse=True)
        return (~inds[:,b].any(2))[rev]
    return join(loss(A,B)),join(loss(B,A).T)

dstar=(8*R1-7)/5
def schedule(gaps,slides):
    return [(dstar-1.4*gaps[i-1],s,gaps[i]) for i,s in enumerate(slides)]
def relay(d,t,g):
    A=spoke(d,t)
    link=A[0]+[-.6-.8*g,.8-.6*g,0]
    return np.r_[A,link[None,:]]

gaps=[.01,.02,.03,.04]
lips=C/2-3.5
slides=[(1.4-lips-seed(d)[0,1])/.8 for d,t,g in schedule(gaps,[0]*4)]
def package(gaps=gaps,slides=slides):
    sched=schedule(gaps,slides)
    Xs=[relay(*z)for z in sched]
    G=np.r_[H,np.vstack([rot(x,i)for i,x in enumerate(Xs)])]
    assert check(G)
    RR=[]
    for i,x in enumerate(Xs):
        F=np.r_[H,x]
        Y=menu(F,[0.,alpha,-alpha])
        y=advance(Y);Y=compress(np.r_[Y,y[legal(y,F)]])
        P=Y[legal(Y,rot(G,-i))]
        z,_=loadout(P,6)
        RR.append((x,P,z))
    return G,RR
def wheel(V,sign):
    X=[]
    for x,P,z in V:
        listt=[P[t] for t in z if len(t)==6 and (abs(P[t,2])>1.e-5).sum()==1 and int((P[t,2]<0).sum())==(sign<0)]
        X.append(np.array(listt))
    return X


BOX=8.535534
D=16384
BIN=80
N=26
K=13_000_000
U=K//(2*N)
SIDE=8535534*13
HH=480*(K//1000);PP=4935*(K//10000)
def angles():
    t=np.arange(1,2*BIN,2,dtype=np.int64);v=2*BIN
    q=v*v+t*t
    x=((v*v-t*t)*D+q//2)//q
    y=(2*t*v*D+q//2)//q
    return x,y
def nominal(G):
    centers=np.rint((G[:,:2]+BOX/2)*K).astype(np.int64)
    A=np.rint(np.c_[np.cos(G[:,2]),np.sin(G[:,2])]*D).astype(np.int64)
    assert all(tuple(v)in [(16384,0),(13107,9830),(11585,11585)]for v in A)
    return np.c_[centers,A]
def anglecells(held,mode='q'):
    i=np.arange((SIDE+2*U-1)//(2*U))
    mid=(2*i+1)*U
    xy=np.stack(np.meshgrid(mid,mid),axis=-1).reshape(-1,2)
    x,y=xy.T
    valid=(x+2*U-SIDE//2>=abs(y-SIDE//2))&(np.minimum(xy,SIDE-xy).min(1)+U>=K//2)
    if mode=='all':valid=np.minimum(xy,SIDE-xy).min(1)+U>=K//2
    xy=xy[valid]
    for X,Y,c,s in held:
        keep=((abs(xy[:,0]-X)+U)**2+(abs(xy[:,1]-Y)+U)**2>=(979*K//1000)**2)
        xy=xy[keep]
    a,b=angles()
    m=a+b
    live=(np.minimum(xy,SIDE-xy).min(1)+U)[:,None]*D>=PP*m
    for X,Y,c,s in held:
        I=np.flatnonzero((abs(xy[:,0]-X)<2*K)&(abs(xy[:,1]-Y)<2*K))
        x=xy[I,0,None]-X;y=xy[I,1,None]-Y
        cross=abs(c*a+s*b)+abs(c*b-s*a)
        v=np.maximum(abs(c*x+s*y),abs(c*y-s*x))+(c+s)*U
        t=np.maximum(abs(a*x+b*y),abs(a*y-b*x))+m*U
        live[I]&=((D*v>=HH*(c*c+s*s)+PP*cross)|(D*t>=PP*(a*a+b*b)+HH*cross))
    keep=live.any(1)
    return xy[keep],live[keep]
def neighbors(xy,live):
    c,s=angles()
    Q=abs(c[:,None]*c+s[:,None]*s)+abs(c[:,None]*s-s[:,None]*c)
    support=PP*(c*c+s*s+np.array([Q[k].min(0)for k in live]))
    E=np.zeros((len(xy),len(xy)),bool)
    for i in range(0,len(xy),64):
        x=xy[i:i+64,None,0]-xy[None,:,0];y=xy[i:i+64,None,1]-xy[None,:,1]
        m=(abs(x)+2*U)**2+(abs(y)+2*U)**2
        e=m>=2*K*K
        j,k=np.where((m>=K*K)&~e)
        for start in range(0,len(j),4000):
            u,v=j[start:start+4000],k[start:start+4000]
            x1=x[u,v,None];y1=y[u,v,None]
            dot=np.maximum(abs(x1*c+y1*s),abs(x1*s-y1*c))+(c+s)*(2*U)
            e[u,v]=np.any((dot*D>=support[v])&live[u+i],axis=1)
        E[i:i+64]=e
    return E|E.T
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




def audit(out,X,W=W,C=C):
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


root=Path(__file__).parent


def independent():
    # 45 choices are available independently in *each* quadrant.
    data=list(build())
    assert len(data)==45
    assert max(len(y) for d,t,F,P,z,v in data for y in z)==8
    A,a=states(data,8)
    B,b=states(data,7)
    assert all(costs(q).any(0).all() for q in A)
    assert not links(A,A)[0].any()
    L,R=links(A,B)
    I=np.flatnonzero(L.any(0));J=np.flatnonzero(R.any(0))
    assert not (L.any(0)&R.any(0)).any()
    p,q=links(np.r_[B[I],B[J]],B)
    m=p[:len(I)].any(0);n=q[len(I):].any(0)
    assert not (m&n).any()
    # Decoy: greedily select a mixed local maximum. Debit every
    # crossing, including simultaneous conflicts in both interfaces.
    Y,y=states(data,8,-1)
    w0=int(np.flatnonzero((y==[-.2,0.]).all(1))[0])
    arm=Y[w0]
    assert check(np.r_[H,arm])
    X=fan(arm)
    pairs=np.column_stack(np.where(np.triu(sat(X,X)<-1.e-10,1)))
    # Each seam duplicates the x=1.5 cardinal owner; remove exactly
    # the counter-turn copy in each rotated arm. Four disjoint
    # conflicts are unavoidable even if other donors may also go.
    assert len(arm)==10
    q=np.flatnonzero(arm[:,2]<-.01)
    assert len(q)==1
    mv=10*np.arange(4)+q[0]
    chord=costs(arm)
    assert np.array_equal(chord.sum(0),[1,1]) and (chord.sum(1)<=1).all()
    paid=np.r_[H,np.delete(X,mv,0)]
    assert check(paid)
    record=dict(templates=len(data),counts=[len(A),len(B)],mixed_local_8=len(Y),leaves=sum(t[-1]for t in data),
                join_edges=[int(L.sum()),int(R.sum())],forward7=[int(len(I)),int(m.sum())],
                backward7=[int(len(J)),int(n.sum())],shared_middle=0,upper_for_finite_menu=61,
                chosen_phase=y[w0].tolist(),decoy_arm=arm.tolist(),unpaid_claim=len(X)+len(H),
                collisions=pairs.tolist(),removed=mv.tolist(),after_removal=len(paid))
    return record,paid

def regime(G,sets,sign):
    # Both arms have the same slots and one payer sign changed.
    X=wheel(sets,sign)
    m=[links(X[i],X[(i+1)%4])[0]for i in range(4)]
    paths=np.where(m[0][:,:,None,None]&m[1][None,:,:,None]&m[2][None,None,:,:]&m[3].T[:,None,None,:])
    assert len(paths[0])>0
    score=[np.array([int((abs(sat(r,sets[i][0]))<1.e-9).sum())for r in x]) for i,x in enumerate(X)]
    j=np.argmax(sum(a[p]for a,p in zip(score,paths)))
    local=[x[p[j]]for x,p in zip(X,paths)]
    Y=np.vstack([rot(x,i)for i,x in enumerate(local)])
    paid=np.r_[G,Y]
    assert len(paid)==61 and check(paid)
    gaps=[]
    for i,(_,_,z) in enumerate(sets):
        assert max(map(len,z))==6
        A,B,F=sets[i][0]
        J=local[i][abs(local[i][:,2])>.01]
        assert len(J)==1 and np.sign(J[0,2])==sign
        # The fifth upright at the far shoulder of the preceding arm.
        target=np.array([lips,lips+2,0])
        prior=local[(i-1)%4]
        assert np.min(np.max(abs(prior-target),axis=1))<1e-10
        g=sat(F[None,:],rot(sets[(i+1)%4][0][:1]))[0,0]
        pair=sat(target[None,:],rot(J))[0,0]
        loss=sat(np.r_[Z,A[None,:]],np.array([A,B,F]))
        cuts=[g,pair,loss[0,0],loss[1,1],loss[1,2],sat(B[None,:],J)[0,0]]
        assert max(map(abs,cuts[:1]+cuts[2:]))<1.e-9
        if sign==-1:assert abs(pair)<1e-9
        else:assert .065<pair<.066
        gaps.append(cuts)
    return paid,dict(patch_sizes=list(map(len,X)),links=[int(z.sum())for z in m],
                     closures=len(paths[0]),contacts=gaps,selected=[int(t[j])for t in paths])

def capacity(G,assembly):
    # Remove the key, all four A's and one outward bank post per arm.
    freed=np.array([0,25,28,31,34,4,10,16,22])
    slots=np.setdiff1d(np.arange(len(G)),freed)
    assert len(slots)==28
    marks=nominal(G[slots])
    assert D==16384 and BIN==80 and K==13_000_000 and 2*U*N==K
    assert SIDE==110961942 and 20*SIDE*D**2<2**63
    assert .480*(1+.010+1/D)+.010*1.415<.5 and .4935*(1+1/80+1/D)<.5
    xy,live=anglecells(marks,'all')
    diff=xy-SIDE//2
    inner=(diff*diff).sum(1)<(16*K//10)**2
    tags=np.full(len(xy),-2)
    tags[inner]=-1
    z=[]
    for k in range(-1,4):
        a,b=(diff@rotm[(-k)%4]).T
        sel=(~inner)&(a+2*U>=abs(b)) if k>=0 else inner
        tags[sel&(tags==-2)]=k
        E=neighbors(xy[sel],live[sel])
        reduced,labels,trace,_=color(E)
        assert len(reduced)==(5 if k<0 else 7)
        for j in range(len(reduced)):
            q=labels==j
            assert not E[np.ix_(q,q)].any()
        z.append(dict(folds=trace,angle_cells=int(live[sel].sum()),
                      digest=hashlib.sha256(np.c_[xy[sel],labels].astype('<i4').tobytes()).hexdigest()))
    assert np.min(tags)==-1
    lookup={tuple((p-U)//(2*U)):i for i,p in enumerate(xy)}
    witnesses={}
    for name,Q in assembly.items():
        others=np.delete(Q,slots,axis=0)
        displacement=np.max(abs((Q[slots,:2]+BOX/2)-marks[:,:2]/K))
        assert displacement<1e-6
        ids=[lookup[tuple(g)]for g in np.floor((others[:,:2]+BOX/2)*N).astype(int)]
        a=np.floor(np.tan((others[:,2]%(np.pi/2))*.5)*BIN).astype(int)
        assert live[ids,a].all()
        hist=np.bincount(tags[ids]+1).tolist()
        assert hist==[5,7,7,7,7]
        witnesses[name]=hist
    return dict(bound=28+sum(p['folds'][-1]for p in z),ids=slots.tolist(),anchors=marks.tolist(),
                chart=BOX,guard=.010,cell_count=len(xy),angle_cells=int(live.sum()),
                orientation_den=D,xy_den=K,classes=z,counts=witnesses)

def run():
    assert __debug__
    decoy,Q=independent()
    print('independent',decoy['counts'],decoy['collisions'],decoy['after_removal'])
    G,V=package()
    records={};host={}
    for sign,name in [(-1,'mixed'),(1,'same')]:
        host[name],records[name]=regime(G,V,sign)
    proof=capacity(G,host)
    print('proved',proof['bound'],proof['counts'])
    controls={}
    for k,X in {**host,'debited':Q,'register':G}.items():
        controls[k]=audit(root/k,X+[C/2,C/2,0])
        print(k,len(X),controls[k]['v20']['side'])
    body=dict(target=W,reference=L,base=C,pins=pins,random_seed=None,
              schedule=schedule(gaps,slides),case=records,independent=decoy,cap=proof,controls=controls)
    out=root/'receipt.json'
    out.write_text(json.dumps(body,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(sha(out),'CPU_s',process_time()-tick,'peak_RSS_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':run()
