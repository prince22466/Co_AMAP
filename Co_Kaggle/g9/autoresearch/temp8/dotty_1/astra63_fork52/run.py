"""50 to 52: opposite-grain paid crossing. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=7.7021067811865532
L=7.571428571428577
def sha(path):return hashlib.sha256((Path("submissions")/path if path=="submission_13.csv" else Path(path)).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (50,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(50)
C=7.702101
g=np.arange(50)
a=np.arctan(.75)
kept=g[(abs(q[:,2])<.001)&~np.isin(g,[16,43])]
low=np.arange(17,23)
release=[16,43,23,24,25,26]
Z=q.copy()
Z[kept,:2]+=(q[kept,:2]>L/2)*(C-L)
G=Z[kept]
def limb(X,back=True):
 X=X.copy();X[:,:2]=C-X[:,:2]
 if back:X[:,[0,1]]=X[:,[1,0]];X[:,2]=-X[:,2]
 return X
def sat(A,B):
    i,j=np.indices((len(A),len(B)))
    return sat_pairs(A,B,i.ravel(),j.ravel()).reshape(len(A),len(B))
def fork(x=0,y=0,back=True):
 X=q[low].copy()
 X[:,:2]+=[x,y]
 return np.r_[G,X,limb(X,back)]
def posts():
 return np.array([[C-.5-i,.5+j,0.]for b in range(4,7)for i in range(b+1)for j in [b-i]])
P=posts()
P=np.r_[P,limb(P,False)]
def valid(A,H,tol=1.e-10):
    T=cKDTree(A[:,:2]).sparse_distance_matrix(cKDTree(H[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
    g=sat_pairs(A,H,T.row,T.col)
    keep=np.ones(len(A),bool)
    keep[T.row[g<-tol]]=False
    v=verts(A);keep&=np.minimum(v,C-v).min((1,2))>=-tol
    return keep

def seam(x=2+np.sqrt(.5),t=np.pi/4):
 X=x+np.arange(3)*np.sqrt(.5)
 return np.c_[X,C-X,np.full(3,t)]

def retile(t=np.arctan(.75),r=.1,delu=.19,n=.2,boost=0):
 c,s=np.cos(t),np.sin(t)
 hh=.5*(1+c+s)
 U=1.5*(s+c)+hh+1
 V=-(C-3.5)*s+1.5*c+hh+1+boost
 K=np.array([[-1-delu,1-r],[-1,-r],[-1,-1-r],[-delu,1-r+n],[0,0],[0,-1]])+[U,V]
 A=np.c_[K@np.array([[c,s],[-s,c]]),np.full(6,t)]
 return A
def joint52(t=np.arctan(.75),r=.1,delu=.19,n=.2,boost=0,back=True):
 A=retile(t,r,delu,n,boost)
 return np.r_[G,A,limb(A,back)]

t=2*np.arctan(42/125)

def stem(t):
 c,s=np.cos(t),np.sin(t)
 X=np.array([[-4/21,1.5],[0,.5],[0,-.5],[4/21,-1.5]])
 return np.c_[X@np.array([[c,s],[-s,c]])+C/2,np.full(4,t)]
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
BOX=7.70711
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




def filterr(A,e,lab):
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

def tighten(A0,e,lab,k=28):
 xy,A,_,p,c,s,h=A0
 na=len(c)
 t=np.arange(na)*np.pi/(2*na)
 q=np.abs(np.cos(t[:,None]-t[None,:]))+np.abs(np.sin(t[:,None]-t[None,:]))
 D=.5*p*(1+q)-1e-8
 m=int(np.max(lab))+1
 A=A.copy()
 hist=[int(A.sum())]
 while True:
    score=A.sum()
    for b in range(m):
       V=np.flatnonzero(A.any(1)&(lab==b))
       B=np.flatnonzero(A.any(1)&(lab!=b))
       if not len(V):return dict(missing=b,visits=hist,remaining=np.bincount(lab[A.any(1)],minlength=m).tolist())
       # Deliberately skip tests for distant cells.
       X=xy[B,None,0]-xy[V,0];Y=xy[B,None,1]-xy[V,1]
       I=np.flatnonzero(((abs(X)-1/k)**2+(abs(Y)-1/k)**2).max(1)<2.05)
       if not len(I):continue
       d=e[np.ix_(B[I],V)]
       mi=np.array([D[:,A[i]].min(1)for i in V])
       for j in range(0,len(I),10):
           K=I[j:j+10]
           U=B[K]
           x=X[K,:,None];y=Y[K,:,None]
           F=np.maximum(abs(c*x+s*y),abs(c*y-s*x))+h/k
           M=np.where(A[V],F,-100).max(2)
           ok=(np.maximum(F,M[:,:,None])>=mi)&d[j:j+10,:,None]
           A[U]&=ok.any(1)
    hist.append(int(A.sum()))
    if hist[-1]==score:break

 raise AssertionError("necessary angle support survived")
root=Path(__file__).parent

def proof(X):
 # Keep just the two final teeth per end, not the four behind them.
 fixed=np.r_[0:32,36:38,42:44]
 K=X[fixed]
 other=np.delete(X,fixed,axis=0)
 k,na=32,80;hs=.49
 assert hs*(1+np.deg2rad(.4))+.0045*np.sqrt(2)<.5
 A=cover(np.c_[K,np.zeros((len(K),2))],k,na,Hs=hs)
 e=joint(*A,k)
 E,lab,trace,piv=color(e)
 for j in range(len(E)):
    m=np.flatnonzero(lab==j)
    assert not e[np.ix_(m,m)].any()
 assert 14<=len(E)<=15
 rec=dict(fixed=fixed.tolist(),held=len(K),trace=trace,classes=np.bincount(lab).tolist(),
        upper=14,guard_xy=.0045,guard_angle_degrees=.4,box=BOX,proxy=hs,
        k=k,na=na,options=int(A[1].sum()),
        coloring=hashlib.sha256(np.c_[np.floor(A[0]*k),lab].astype('<i4').tobytes()).hexdigest())
 if len(E)>14:
    active,hist=filterr(A,e,lab)
    assert len(set(lab[active]))==15
    rec['arc']=hist
    B=[a[active]if i<3 else a for i,a in enumerate(A)]
    rec['angle_arc']=tighten(B,e[np.ix_(active,active)],lab[active],k)
 m={tuple(q):j for j,q in enumerate(np.floor(A[0]*k).astype(int))}
 x=np.array([m[tuple(z)]for z in np.floor(other[:,:2]*k).astype(int)])
 y=np.rint(other[:,2]*na*2/np.pi).astype(int)%na
 assert A[1][x,y].all()and len(set(lab[x]))==len(x)==14
 rec['actual_colors']=lab[x].tolist()
 return rec
def arm(back):
 name='opposite' if back else 'same'
 H=joint52(t,back=back)
 R=np.flatnonzero(valid(P,H))
 assert R.tolist()==([1,2,3]if back else [3,21])
 rows={'stem':stem(t),'line':seam()}
 candidates={}
 for label,J in rows.items():
    U=np.r_[H,P[R],J]
    A=sat(U,U)
    bad=np.transpose(np.where(np.triu(A<-1e-10,1)))
    clashes=[(int(i),int(j),A[i,j])for i,j in bad]
    candidates[label]=dict(count=len(U),clashes=clashes)
 key='line'if back else 'stem'
 assert not candidates[key]['clashes']
 X=np.r_[H,P[R],rows[key]]
 rec=audit(root/name,X)
 d=np.abs(H[32:]-fork(back=back)[32:]).max(0)
 assert d[:2].max()<.07 and d[2]<.02
 rec.update(arm=name,host=len(H),post_ids=R.tolist(),phase=t,post_test=candidates,
            bridge=key,delta=d.tolist(),cover=proof(X))
 print(name,rec['n'],rec['upright'],'upright',rec['v20']['side'],rec['cover']['trace'])
 return rec
def main():
 assert abs(verts(q).max()-L)<1e-10
 assert np.max(abs(q[low,2]-a))<1e-10 and len(kept)==32
 # Measure the binding shoulder chain at original and new bearings.
 rows={}
 for angle in [a,t]:
    H=joint52(angle)
    S=np.r_[H,P[[1,2,3]],seam()]
    A=sat(S,S)
    c,s=np.cos(angle),np.sin(angle)
    e=np.array([c,s]);f=np.array([-s,c])
    hh=.5*(1+c+s)
    u=1.5*(s+c)+hh+1
    v=-(C-3.5)*s+1.5*c+hh+1
    margin=(C-(c+s)*u-(c-s)*v-c)/np.sqrt(2)-.5
    assert abs(margin-A[36,48])<1e-10 and abs(margin-A[42,48])<1e-10
    assert abs(A[2,32]-(c-s-.19))<1e-10
    assert np.max(abs(H[36,:2]-u*e-v*f))<1e-10
    rows[str(np.rad2deg(angle))]=dict(stem_clearance=margin,corner_clearance=c-s-.19)
 result=dict(pins=pins,source=audit(root/'source',q),kept=kept.tolist(),low=low.tolist(),
             old_debt=release,L=L,W=W,C=C,margins=rows,
             same=arm(False),opposite=arm(True))
 f=root/'receipt.json'
 f.write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+'\n')
 print(rows,result['opposite']['cover'].get('angle_arc'))
 print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':main()

