"""209: chirality exchange across a four-sector orbit. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=14.9363224412595
L=14.941322441259507
def sha(path):return hashlib.sha256((Path("submissions")/path if path=="submission_13.csv" else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (209,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(209)
C=14.936315
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))
r=q-[L/2,L/2,0]
ii=np.arange(len(q))
α=-r[0,2]
c,s=np.cos(α),np.sin(α)
R=np.array([[c,-s],[s,c]])
N=ii[np.minimum(r[:,0],r[:,1])>1e-8]
A=N[abs(r[N,2])<.1]
B=N[abs(r[N,2])>.1]
uv=r[:,:2]@R.T
def rot(Z,j=1):
 return np.c_[Z[:,:2]@np.array([[[1,0],[0,1]],[[0,1],[-1,0]],[[-1,0],[0,-1]],[[0,-1],[1,0]]])[j%4],Z[:,2]]
def fan(Z):return np.vstack([rot(Z,j) for j in range(4)])
def bank(W):
 b=W/2-.5
 return np.array([[b-i if i<6 else 7-b,b-j,0.]for j,n in enumerate([7,4,4,4,4,3,2])for i in range(n)])
def core(d):
 return np.array([[i+d,j-d]for i in range(1,4)for j in range(1,4)]+[[d,j]for j in range(1,4)])
def exact(W,ang=α,d=.10139891):
 c,s=np.cos(ang),np.sin(ang)
 l=(W/2-4-.5*(c+s)-s*np.arange(4,7)-s*np.array([-d,0,d]))/c
 v=np.array([[l[k-4]-j,k+d*(min(1,j+k-5))]for k in range(4,7)for j in range(9-k)])
 z=np.vstack([core(d),v])
 return np.c_[z@np.array([[c,-s],[s,c]]),np.full(len(z),-ang)]
def F(W,ang=α,d=.10139891):
 return np.vstack([fan(np.vstack([exact(W,ang,d),bank(W)])),[0,0,-ang]])
def clashes(P,w,eps=1e-8):
 i,j=np.where(np.triu(sat(P,P)<-eps,1))
 d=sat_pairs(P,P,i,j)
 return np.c_[i,j,d]
a=2*np.arctan(3/20);c,s=np.cos(a),np.sin(a)
d=.14
P=F(C,a,d)
qv=np.array([20,23,29,30,102,103])
Group=np.array([(qv+52*j)%208 for j in range(4)])
K=np.setdiff1d(ii,Group.ravel())
H=P[K]
def cells(H,N,Hs,BOX):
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

def cover(H,N,NA,points,Hs,BOX):
    xy=points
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
    keep=active.any(1);xy=xy[keep];active=active[keep]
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



BOX=14.941323
def filterr(e,lab):
 N=int(max(lab))+1
 active=np.ones(len(e),bool)
 hist=[len(e)]
 while True:
    Z=active.copy()
    for j in np.arange(N):
       b=active & (lab==j)
       Z&=e[:,b].any(1)|b
    if np.array_equal(Z,active):break
    active=Z
    hist.append(int(active.sum()))
    if not active.any():break
 return active,hist

def support(P,Q,w,r,w2=0,r2=0):
    # Separable upper test for any two pose bins.
    h=w+w2
    x=P[:,None,0]-Q[None,:,0];y=P[:,None,1]-Q[None,:,1]
    a=P[:,None,2];b=Q[None,:,2];c=np.cos(a);s=np.sin(a);u=np.cos(b);v=np.sin(b)
    D=abs((a-b+np.pi/4)%(np.pi/2)-np.pi/4)
    d=np.maximum(D-r-r2,0.)
    H=.5*(1+np.cos(d)+np.sin(d))
    def sep(c,s,t):
        X=abs(c*x+s*y);Y=abs(c*y-s*x)
        return np.maximum(X+t*Y,Y+t*X)+h*(abs(c)+abs(s)+2*t)
    return (np.maximum(sep(c,s,r),sep(u,v,r2))>=H-1e-8)&((abs(x)+h)**2+(abs(y)+h)**2>=1.-1e-8)

def clean(T,w,r):
    d=np.maximum(abs((T[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)-r,0.)
    P=T[(np.abs(T[:,:2]).max(1)+.5*(np.cos(d)+np.sin(d)))<=BOX/2+w+1e-8]
    if not len(P):return P
    A=H[(H[:,1]>P[:,1].min()-1.6)&(H[:,0]>P[:,0].min()-1.6)&(H[:,0]<P[:,0].max()+1.6)]
    return P[support(P,A,w,r,.001,.001).all(1)]

def narrow(D,w,r,history):
    D=[clean(p,w,r) for p in D]
    seen=sum(map(len,D))+1
    while sum(map(len,D))<seen:
        seen=sum(map(len,D))
        history.append(list(map(len,D)))
        for j in np.argsort(list(map(len,D))):
           if not len(D[j]):return None
           Q=D[j]
           for i,p in enumerate(D):
              if i==j:continue
              if not len(p):return None
              # Free support exists for each p with one possible distant mate
              d=((p[:,:2]-Q[0,:2])**2).sum(1)
              keep=d>=2.01
              L=np.where(~keep)[0]
              for a0 in range(0,len(L),500):
                b=L[a0:a0+500]
                for b0 in range(0,len(Q),256):
                    keep[b]=support(p[b],Q[b0:b0+256],w,r,w,r).any(1)
                    b=b[~keep[b]]
                    if not len(b):break
              D[i]=p[keep]
              if not len(D[i]):history.append(list(map(len,D)));return None
    return D

def adapt(paidZ,k=16,na=48):
    hs=.497
    assert hs*(1+.001)+.001*np.sqrt(2)<.5
    z=sector_cover(H,BOX,k,na,hs)
    e=joint(*z,k)
    E,l,trace,piv=color(e)
    assert len(E)==6
    for c0 in range(6):
        i0=np.flatnonzero(l==c0)
        assert not e[np.ix_(i0,i0)].any()
    # Check paid seams in the angular and center cover *before* any six-only pruning.
    idx={tuple(ij):n for n,ij in enumerate(np.floor(z[0]*k).astype(int))}
    hard={}
    for hand,points in paidZ.items():
        tx=np.array([idx[tuple(g)]for g in np.floor((points[:,:2]+BOX/2)*k).astype(int)])
        tt=np.rint(points[:,2]*2*na/np.pi).astype(int)%na
        assert z[1][tx,tt].all()and len(set(l[tx]))==5
        hard[str(hand)]=l[tx].tolist()
    x,h=filterr(e,l)
    i,j=np.nonzero(z[1][x])
    D=np.c_[z[0][x][i]-BOX/2,j*np.pi/(2*na)]
    labels=l[x][i]
    D=[D[labels==j]for j in range(len(E))]
    rec=dict(box=BOX,proxy=hs,guard=.001,bin_count=na,matrix_per_unit=k,classes=trace,
             original_counts=np.bincount(l).tolist(),checked=hard,angle_options=int(z[1].sum()),
             propagation=h,refinement=[],upper=205,
             graph_sha=hashlib.sha256(np.c_[np.floor(z[0]*k),l].astype('<i4').tobytes()).hexdigest())
    w=.5/k;r=np.pi/(4*na)
    for h in range(5):
        history=[]
        D=narrow(D,w,r,history)
        rec['refinement'].append(dict(w=w,r=r,steps=history))
        print('level',h,history[-1])
        if D is None:return rec
        w/=2;r/=2;sh=np.array([[a,b,c]for a in [w,-w]for b in[w,-w]for c in [r,-r]])
        D=[(p[:,None,:]+sh[None,:,:]).reshape(-1,3)for p in D]
    raise AssertionError("all-bearing guard remains open")
def pair(b):
    h=.5*(np.cos(b)+abs(np.sin(b)))
    x=6-C/2+h; y=C/2-1-h-max(0,np.sin(b))
    return np.array([[x,y,b],[x+np.cos(b),y+np.sin(b),b]])
from scipy.optimize import brentq
def shift(hand):
 a1=brentq(lambda t:sat(pair(hand*t)[[1]],P[[19]])[0,0],0,.11)
 X=pair(hand*a1);Z=np.vstack([X,P[[102,30,29]]])
 return Z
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

def sector_cover(fixed,box,n,bins,hs):
    # A single wedge suffices by C4 of the nominal substrate.
    A=np.c_[fixed+[box/2,box/2,0],np.zeros((len(fixed),2))]
    pairxy=(np.argwhere(cells(A,n,hs,box))+.5)/n
    x,y=(pairxy-box/2).T
    return cover(A,n,bins,points=pairxy[y+1/n+1e-8>=np.abs(x)],Hs=hs,BOX=box)

def short_proof(Z):
    # Hold the paired bridge only, all other registers free.
    X=np.vstack([H,Z[:2]])
    n=64;bins=96
    z=sector_cover(X,C,n,bins,.5)
    b=z[0]-C/2
    l=b.min(0)-.5/n;u=b.max(0)+.5/n
    cut=C/2-np.sqrt(.5)
    assert l[1]>cut-(np.sqrt(.5)-.5)+1e-7
    assert C/2-.5<cut+(np.sqrt(.5)-.5)+1e-8  # exact wall gives equality
    # The left and right exterior barriers are fixed posts 99 and 28.
    assert abs(P[99,0]+.5-(6-C/2))<1e-8 and abs(P[28,0]-.5-(C/2-5))<1e-8
    assert l[0]>6-C/2 and u[0]<C/2-5
    assert (abs(P[[99,28],1]-cut)<.5-1e-8).all() and C-11<4
    return dict(cells=len(b),bins=int(z[1].sum()),box=C,lo=l.tolist(),hi=u.tolist(),
        chord_y=cut,chord_width=C-11,max_returns=3)

def paid(direction):
    if direction==0:
        X=np.array([[7.5-C/2,C/2-1.5,0.]])
        return np.vstack([P[[103]],X,P[[102,30,29]]])
    Z=shift(direction)
    assert abs(sat(Z[[0]],P[[100]])[0,0])<1e-9
    assert abs(sat(Z[[1]],P[[19]])[0,0])<1e-9
    assert abs(sat(Z[[0]],Z[[1]])[0,0])<1e-9
    contacts=sat(Z[:2],P[[102,30]])
    assert abs(contacts[(0,0)if direction<0 else (1,1)])<1e-8
    assert contacts[(1,1)if direction<0 else (0,0)]>.03
    return Z
def main():
    assert abs(verts(q).max()-L)<1e-10
    assert len(B)==24 and len(A)==28 and np.sum(abs(r[:,2])>.1)==97
    assert np.abs(np.sort(np.abs(r[:,2]))[-97:]-α).max()<1e-9
    assert np.abs(r[179,:2]).max()<1e-9
    assert abs(c-391/409)<1e-12 and abs(s-120/409)<1e-12
    assert len(H)==185 and len(np.unique(Group))==24
    M=F(L,α,uv[44,0])
    out=dict(L=L,C=C,gate=W,pins=pins,d=d,a=a,owner_angle=α,
             owner_phase=uv[44,0],paid_arms={},assemblies={},
             source=audit(root/'source',q,L+8e-6,L),
             calibrated=audit(root/'calibrated',M+[L/2,L/2,0],L+8e-6,L))
    # Rational register, before assigning a seam role to the adjacent sector.
    G=clashes(P,C)
    assert len(G)==12
    expected=[(20,103),(23,29),(23,30)]
    assert {tuple(map(int,g[:2]))for g in G}=={
        tuple(sorted(((i+j*52)%208,(l+j*52)%208)))for j in range(4)for i,l in expected}
    # Two disjoint collision edges per seam; cutting exactly those two returns is legal.
    out.update(seams=Group.tolist(),held=K.tolist(),old_collisions=G.tolist(),
               held_only=audit(root/'held',H+[C/2,C/2,0]))
    paidZ={h:paid(h)for h in [-1,0,1]}
    for hand,Z in paidZ.items():
        rec=dict(poses=Z.tolist(),roof_contact=sat(Z[:2],P[[102,30]]).tolist(),
                 old_seat_conflicts=sat(Z,P[qv]).tolist(),half_chord=short_proof(Z))
        out['paid_arms'][str(hand)]=rec
    for name,hands in [('no_change',None),('straight',[0]*4),('negative',[-1]*4),
                       ('positive',[1]*4),('alternating',[-1,1,-1,1])]:
        S0=np.vstack([rot(P[qv[2:]]if hands is None else paidZ[hands[j]],j)for j in range(4)])
        X=np.vstack([H,S0])
        rec=audit(root/name,X+[C/2,C/2,0])
        rec.update(pattern=hands,missing=209-len(X))
        assert len(X)==(201 if hands is None else 205)
        out['assemblies'][name]=rec
        print(name,rec['n'],rec['upright'],rec['v20']['side'])
    out['free_seam_guard']=adapt(paidZ)
    f=root/'receipt.json'
    f.write_text(json.dumps(out,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':main()

