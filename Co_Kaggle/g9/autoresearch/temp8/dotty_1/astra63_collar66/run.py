"""50 to 66: rational core and two-arm collar. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=8.651854249492387
L=7.571428571428577
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (50,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(50)
C=8.651848
idx=np.arange(50)
mask=(q[:,0]>L-1)|(q[:,1]>L-1)
F=q[~mask].copy()
a=np.arctan(.75)
def posts():
    # 22 directed runs. The 23rd right-knee position is not pinned.
    X,Y=C-.5,L-.5
    return np.array([[X,i+.5,0] for i in range(6)]+[[i+.5,X,0] for i in range(6)] +
                    [[Y,i+.5,0] for i in range(4)]+[[i+.5,Y,0] for i in range(6)])
R=posts()
H=np.r_[F,R]
def sat(A,B):
    i,j=np.indices((len(A),len(B)))
    return sat_pairs(A,B,i.ravel(),j.ravel()).reshape(len(A),len(B))
def key(ang=a):
    # Outer L crown, incoming right post and castellation. 
    e=(np.cos(ang)+np.sin(ang))*.5
    x=C-1-e
    y=q[44,1]+(.5*(1+np.cos(a-ang)+np.sin(a-ang))-.8*(x-q[44,0]))/.6
    m=C-e
    k=m-.5-e
    y1=y+.5+e
    return np.array([[x,y,ang],[C-1.5,y1,0],[k,y1+1,0],[k,y1+2,0],[C-.5,k,0],[m,m,ang]])
def build(ang=a):
    X=key(ang)
    Z=R.copy()
    d=X[2,0]-6.5
    Z[:6,1]+=d
    Z[6:12,0]+=d
    Z[16:,0]+=d
    return np.r_[F,Z,X]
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
BOX=8.65686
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



def freed(toprun=.655,rrun=.655,shift=.081):
    B=np.c_[H,np.zeros((len(H),2))]
    for j in range(22):
        right=j<6 or 12<=j<16
        outer=j<12
        v=1 if right else 0
        m=1-v
        w=toprun if not right else rrun
        U=B[37+j]
        U[m]+=(-1 if outer else 1)*shift/2
        U[3+m]=shift/2
        U[v]+=w/2
        U[3+v]=w/2
    return B

def proof(arms):
    # Motion and rotation allowance for each of the 59 hosts in addition
    # to the (independent) longitudinal and transverse shifts in freed().
    hs=.49
    assert hs*(1+np.deg2rad(.4))+.004*np.sqrt(2)<.5
    B=freed();assert len(B)==59
    k,na=32,80
    A=cover(B,k,na,Hs=hs)
    e=joint(*A,k)
    E,lab,trace,piv=color(e)
    assert len(E)==6
    for i in range(len(E)):
        part=np.flatnonzero(lab==i)
        assert not e[np.ix_(part,part)].any()
    # Check all hard witnesses directly against the preimage coloring.
    m={tuple(q):i for i,q in enumerate(np.floor(A[0]*k).astype(int))}
    matches={}
    for key,Z in arms.items():
        assert np.all(abs(Z[:59,:2]-B[:,:2])<=B[:,3:]+1e-10)
        assert np.all(abs(Z[:59,2]-B[:,2])<1e-10)
        X=Z[59:]
        x=np.array([m[tuple(z)]for z in np.floor(X[:,:2]*k).astype(int)])
        y=np.rint(X[:,2]*na*2/np.pi).astype(int)%na
        assert A[1][x,y].all()and len(set(lab[x]))==len(x)==len(E)
        matches[key]=lab[x].tolist()
    return dict(k=k,na=na,options=int(A[1].sum()),upper=len(E),trace=trace,
           coloring=hashlib.sha256(np.c_[np.floor(A[0]*k),lab].astype('<i4').tobytes()).hexdigest(),
           classes=np.bincount(lab).tolist(),covered=matches,box=BOX,host=59,
           longitudinal=.655,transverse=.081,spin_deg=.4,additional_xy=.004)

root=Path(__file__).parent
def report(tag,X):
    assert len(X)==65 and np.array_equal(X[:37],F)
    G=sat(X,X)
    links=[(int(i),int(j))for i,j in zip(*np.where(np.triu(abs(G)<1e-8,1)))if j>=59]
    assert set([(31,59),(59,60),(60,61),(61,62),(62,64),(63,64),
                ((60,63) if tag=="linked" else (61,63)),
                (42,63),(48,62),(58,61)])<=set(links)
    assert idx[~mask][31]==44
    data=audit(root/tag,X)
    data.update(key=X[59:].tolist(),links=links,phase=X[37,1]-.5,
                key_angle_deg=np.rad2deg(X[59,2]),nominal_count=len(X))
    return data

def main():
    assert len(q)==50 and abs(verts(q).max()-L)<1e-10
    tilted=idx[abs(q[:,2])>.01]
    assert len(tilted)==16 and np.max(abs(q[tilted,2]-a))<1e-10
    assert len(F)==37 and not np.any(mask[tilted])
    calibration=np.r_[q,[[L+.5,j+.5,0.]for j in range(7)],
                        [[j+.5,L+.5,0.]for j in range(8)]]
    assert abs(verts(calibration).max()-L-1)<1e-10
    arms={'plain':build(0.),'linked':build(a)}
    work={tag:report(tag,X)for tag,X in arms.items()}
    for tag,d in work.items():
        print(tag,d['n'],d['upright'],'upright, width',d['v20']['side'])
    assert work['plain']['upright']==49 and work['linked']['upright']==47
    # Projection floor of the chosen rational contact chain only.
    width_lb=(.6*(q[44,1]+3.7)+1+.8*(q[44,0]+1.7))/1.4
    assert abs(width_lb-6337/735)<1e-10
    data=dict(pins=pins,L=L,C=C,W=W,
        angle_degrees=float(np.rad2deg(a)),tilted=tilted.tolist(),
        release=idx[mask].tolist(),held=idx[~mask].tolist(),anchor_link_width_lb=width_lb,
        source=audit(root/'source',q),calibration=audit(root/'calibration',calibration),
        arms=work,cover=proof(arms))
    f=root/'receipt.json'
    f.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(data['cover'])
    print(sha(f),'cpu',process_time()-tick)
if __name__=='__main__':main()

