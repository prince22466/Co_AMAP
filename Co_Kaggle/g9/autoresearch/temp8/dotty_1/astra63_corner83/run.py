"""n82 donor: a six-tooth broken outer rank, plus a joint nine-seat exclusion."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=9.62975764863109
L=9.63475764863109
BOX=9.63476
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='82'])

CLEAN=A.copy()
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
N=len(A)
np.set_printoptions(precision=6,suppress=True,linewidth=150)
def contacts(P=A,reach=1.415):
    pairs=cKDTree(P[:,:2]).query_pairs(reach,output_type='ndarray')
    i,j=pairs.T
    vec=P[j,:2]-P[i,:2]
    a=P[i,2];b=P[j,2]
    AN=np.stack([a,a+np.pi/2,b,b+np.pi/2],1);axes=np.stack([np.cos(AN),np.sin(AN)],2)
    pr=np.einsum('iab,ib->ia',axes,vec)
    axes*=np.sign(pr[:,:,None])
    pr=abs(pr)
    C=(np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    H=.5*(1+C)
    M=np.argmax(pr,1)
    return i,j,axes,pr-H[:,None],M,np.rad2deg(abs((a-b+np.pi/4)%(np.pi/2)-np.pi/4))
i,j,axes,pr,M,dab=contacts()
gap=pr.max(1);touch=gap<1e-6
deg=np.bincount(np.r_[i[touch],j[touch]],minlength=N)

R=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
V=A[:,:2]@R
U=np.flatnonzero(abs(A[:,2])<.1)
B=np.flatnonzero(abs(A[:,2])>.1)
S=verts(A).max()

p=1.0000002;pad=1e-6
def held(w=W,t=.5):
 P=A.copy();P[:,:2]=A[:,:2]*p+pad
 D=w-p*S-2*pad
 P[U,:2]+=(A[U,:2]>5)*D
 P[B,:2]+=D*t
 return P

from scipy.optimize import linprog
M0=np.array([13,3,57,58,59,60,61,9,56])
def pay(P,extra,budget=.4,trace=False):
 free=np.r_[M0,82]
 # can move each of H=9 physical junction units, fitting actual hard gauges.
 I=np.full(len(P),-1)
 I[free]=np.arange(len(free))
 z=2*len(free)
 a,b,norm,clear,sel,ang=contacts(P,3.)
 m=norm[np.arange(len(sel)),sel]
 rhs=clear.max(1)-2e-7
 c=np.zeros(z+1);c[-1]=-1.
 B=[];names=[];Z=[]
 for i1,(u,v)in enumerate(zip(a,b)):
    if max(I[u],I[v])<0:continue
    V=np.zeros(z+1)
    if I[u]>=0:V[2*I[u]:2*I[u]+2]=m[i1]
    if I[v]>=0:V[2*I[v]:2*I[v]+2]=-m[i1]
    if extra in [u,v]:
        dy=abs(np.cos(P[u,2]-P[v,2]))+abs(np.sin(P[u,2]-P[v,2]))
        V[-1]=.5*(1. if ((extra==u)==(sel[i1]<2)) else dy)
    B.append(V);names.append((int(u),int(v),sel[i1]));Z.append(rhs[i1]+V[-1])
 for u in free:
    for t in (0,1):
        for d in (-1,1):
            V=np.zeros(z+1);V[2*I[u]+t]=d;V[-1]=hv(P)[u] if u==extra else 0.
            B.append(V);names.append((int(u),int(t),int(d)))
            Z.append((W-P[u,t] if d==1 else P[u,t])-hv(P)[u]-2e-7+V[-1])
 kw={}
 x=linprog(c,B,Z,bounds=[(-budget,budget)]*z+[(0.,1.)],options=dict(threads=1,presolve=False,primal_feasibility_tolerance=1e-10),**kw)
 assert x.success
 Q=P.copy();Q[free,:2]+=x.x[:z].reshape(-1,2)
 if trace:
    print('margin',round(x.x[-1],7),'shift',x.x[:z].reshape(-1,2))
    print([(a,round(y,5))for a,y in zip(names,x.ineqlin.marginals)if y<-1e-6])
 return x.x[-1],Q

P=held();P[B,:2]+=[-.046,.046]
Z=np.vstack([P,[0.,0.,0.]])
def pose(uv,deg=45):
 return [*(np.array(uv)@R),np.deg2rad(deg)]

Z[3]=P[3];Z[82]=pose([4.75,2.77],45);Z[13]=pose([4.745,1.94])
for k in range(57,62):
 Z[k]=pose([5.58+(k-57),1.95])

Z[61,2]=np.deg2rad(39.)
e,q=pay(Z,82)
P1=q[:82].copy()

def frame(P):
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    return np.stack((np.c_[c,s],np.c_[-s,c]),axis=1)
def gauge(P,X,w=W,diag=False):
    a=X[2]; c=np.cos(a);s=np.sin(a); B=np.array([[c,s],[-s,c]])
    v=X[:2]-P[:,:2]
    C=np.abs(np.cos(P[:,2]-a))+np.abs(np.sin(P[:,2]-a))
    U=frame(P)
    own=(np.abs(np.einsum('ijk,ik->ij',U,v)).max(1)*2-1)/C
    new=np.abs(v@B.T).max(1)*2-C
    gh=np.maximum(own,new)
    wall=np.minimum(X[:2],w-X[:2])*2/(abs(c)+abs(s))
    if diag:return wall,gh,own,new
    return min(gh.min(),wall.min())
from fractions import Fraction as F
import math
K=10**15
T=1<<43
G=2500    # 2.5e-12 margin
def rational(P):
    hosts=[]
    for x,y,a in P:
        x=F(str(x));y=F(str(y));a=F(str(a))
        assert abs(a)<F(4,5)
        c=s=0;e=1
        for i in range(25):
            if i%2:s+=e*(-1)**(i//2)
            else:c+=e*(-1)**(i//2)
            e=e*a/(i+1)
        hosts.append(tuple(round(k*K) for k in (x,y,c,s)))
    return hosts

def shadows(X,Y,dx,dy,c,s):
    ac=abs(c);aS=abs(s)
    return abs(c*X+s*Y)+ac*dx+aS*dy,abs(c*Y-s*X)+aS*dx+ac*dy

def circles(H,ids,x,y,u,v,size):
    for j in ids:
        px,py,c,s=H[j]
        nu,nv=shadows(x+u-2*px,y+v-2*py,u-x,v-y,c,s)
        if max(0,nu-K*K)**2+max(0,nv-K*K)**2 < size*size*K*K:
            return j
    return -1
def intersect(H,ids,x,y,u,v,t,l,size,box):
    # All projections exact integers. Compatible entrant orientations described by
    # t<=T*tan(theta/2)<=l. The central one has exact normalized axes and
    # an inner gauge covering the full interval (uniform lower bound).
    q=t+l;d=2*T
    c=d*d-q*q;s=2*d*q;z=d*d+q*q
    g=(size*T)//(T+l-t)-G
    if 2*min(u,v,box-x,box-y)*z<g*(abs(c)+abs(s)):return -2
    for j in ids:
        px,py,a,b=H[j];X=x+u-2*px;Y=y+v-2*py;dx=u-x;dy=v-y
        HN=abs(a*c+b*s)+abs(a*s-b*c)
        nu,nv=shadows(X,Y,dx,dy,a,b)
        if max(nu,nv)*z>=K*K*z+g*HN:continue
        mu,mv=shadows(X,Y,dx,dy,c,s)
        if max(mu,mv)<g*z+HN:return j
    return -1
def integer_cover(P,H,g,box,dirs=True,limit=300000):
    from collections import Counter
    tally=Counter()
    root=64
    W0=box
    cells=[(i*box//root,j*box//root,(i+1)*box//root,(j+1)*box//root) for i in range(root) for j in range(root)]
    n=cKDTree(P[:,:2]).query(np.array([[(x+u)/(2*K),(y+v)/(2*K)]for x,y,u,v in cells]),k=12)[1].tolist()
    arcs=[]
    for (x,y,u,v),idx0 in zip(cells,n):
        todo=[(x,y,u,v)]
        while todo:
            x,y,u,v=todo.pop(); tally['disk']+=1
            if 2*min(u,v,box-x,box-y)<g-G:
                tally['disk_wall']+=1;continue
            if circles(H,idx0,x,y,u,v,g-G)>=0:
                tally['disk_host']+=1;continue
            if (max(u-x,v-y)<K//32):
                arcs.append((x,y,u,v,idx0))
                continue
            r=(x+u)//2;h=(y+v)//2
            todo.extend(((x,y,r,h),(r,y,u,h),(x,h,r,v),(r,h,u,v)))
    tally['disk_unsure']=len(arcs)
    if dirs:
        todo=[(x,y,u,v,-T//2,T//2,ids)for x,y,u,v,ids in arcs]
        while todo:
            x,y,u,v,t,l,ids=todo.pop()
            tally['sat']+=1
            if tally['sat']>limit:
                print('limit',tally,len(todo),[x/K,y/K,u/K,v/K,t/T,l/T])
                return None
            b=intersect(H,ids,x,y,u,v,t,l,g,box)
            if b!=-1:
                if b==-2:tally['sat_wall']+=1
                else:tally['sat_host']+=1
                continue
            if max(u-x,v-y)<1000 and l-t<=4:
                print('survivor',tally,len(todo),[x/K,y/K,u/K,v/K,t/T,l/T]);return None
            if (l-t)*K>=max(u-x,v-y)*T:
                m=(l+t)//2
                todo.append((x,y,u,v,t,m,ids))
                todo.append((x,y,u,v,m,l,ids))
            elif u-x>=v-y:
                m=(x+u)//2
                todo.append((x,y,m,v,t,l,ids))
                todo.append((m,y,u,v,t,l,ids))
            else:
                m=(y+v)//2
                todo.append((x,y,u,m,t,l,ids))
                todo.append((x,m,u,v,t,l,ids))
    return dict(tally)

def audit(path,p,w,extras=(),sizes=()):
    i,j=np.triu_indices(len(p),1)
    gap=sat_pairs(p,p,i,j);v=verts(p)
    assert gap.min()>1.5e-7 and v.min()>1.5e-7 and v.max()<w-1.5e-7
    r=audit_control(path,p,w)
    assert r['n']==len(p)and r['side']<w and len(r['routes'])==4
    info=dict(poses_sha256=sha(path/r['file']),hard_units=len(p),hard_pairs=len(i),min_gap=gap.min(),verification=r)
    if len(extras):
        Q=np.vstack([p,extras]);z=np.r_[np.ones(len(p)),sizes]
        i,j=np.triu_indices(len(Q),1);take=j>=len(p);i=i[take];j=j[take]
        d=Q[j,:2]-Q[i,:2];a,b=Q[i,2],Q[j,2]
        C=abs(np.cos(a-b))+abs(np.sin(a-b))
        def proj(t):
            c,s=np.cos(t),np.sin(t)
            return np.maximum(abs(c*d[:,0]+s*d[:,1]),abs(c*d[:,1]-s*d[:,0]))
        h=np.maximum(proj(a)-.5*(z[i]+C*z[j]),proj(b)-.5*(z[j]+C*z[i]))
        walls=np.minimum(Q[:,:2],w-Q[:,:2]).min(1)-z*hv(Q)
        assert h.min()>1e-7 and walls.min()>1e-7
        info['partial']=dict(gauges=np.c_[extras,sizes].tolist(),gauge_pairs=len(i),min_gap=h.min(),min_wall=walls.min())
    return info

def centers(H,N,Hs=.5):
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
    xy=(np.argwhere(centers(H,N,Hs))+.5)/N if points is None else points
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

def cap(out,host0,host1):
    # The other 73 have independent shift windows, not a rigid core.
    H=np.delete(A,M0,axis=0)
    D=np.where((H[:,:2]>5)|(np.abs(H[:,2])>.1)[:,None],.05,0.)
    H[:,:2]+=D
    H=np.c_[H,D]
    hs=.48
    assert hs*(1+np.deg2rad(.6))+.01*np.sqrt(2)<.5
    k=22;angles=64
    ans=cover(H,k,angles,Hs=hs)
    e=joint(*ans,k)
    E,lab,trace,piv=color(e)
    assert len(E)==9 and E.sum()==9*8
    for v in range(9):
        idx=np.flatnonzero(lab==v)
        assert not e[np.ix_(idx,idx)].any()
    # Check that every exact hard replacement lands in a different class.
    cells=np.floor(ans[0]*k).astype(int)
    lookup={tuple(c):j for j,c in enumerate(cells)}
    arms=[]
    for src in [host0,host1]:
        P=np.delete(src,M0,axis=0)
        assert np.all(abs(P[:,:2]-H[:,:2])<D+.01)
        assert np.max(abs(P[:,2]-H[:,2]))<np.deg2rad(.6)
        indices=[lookup[tuple(c)] for c in np.floor(src[M0,:2]*k).astype(int)]
        bins=np.rint(src[M0,2]*angles*2/np.pi).astype(int)%angles
        assert ans[1][indices,bins].all() and len(set(lab[indices]))==9
        arms.append(lab[indices].tolist())
    path=out/'classes.txt'
    path.write_text(''.join(f'{u} {v} {w}\n'for (u,v),w in zip(cells,lab)))
    return dict(hosts=len(H),outer=BOX,angular_bins=angles,halfside=hs,
                grid_per_unit=k,classes_sha256=sha(path),trace=trace,
                cells_per_class=np.bincount(lab).tolist(),
                allowed_center_angle_cells=int(ans[1].sum()),hard_labels_by_arm=arms,
                total_cap=len(H)+9)
def chain(Q):
    # Specific directional-support check (does not feed the global count cap).
    a=np.deg2rad(6);b=np.deg2rad(39)
    t=.5*(1+np.cos(a)+np.sin(a))
    h=.5*(1+np.cos(b)+np.sin(b))
    u=1+5/np.sqrt(2)+4+t
    v=1-.046*np.sqrt(2)+t
    ub=2+(u+(h-(3/np.sqrt(2)-v)*np.sin(a))/np.cos(a))/np.sqrt(2)
    uv=Q[:,:2]@R
    assert Q[13,0]>4+1/np.sqrt(2) and Q[13,1]>1+1/np.sqrt(2)
    assert np.min(np.diff(uv[[13,57,58,59,60],0]))>1 and uv[61,0]-uv[60,0]>t
    assert uv[61,1]-uv[66,1]>t and uv[61,1]>v
    assert Q[56,0]<W-.5 and Q[56,1]<W-3.5
    assert (uv[56]-uv[61])@np.array([np.cos(a),np.sin(a)])>h
    assert 9.62298<ub<W
    return dict(min_u61=u,min_v61=v,fixed_contacts_floor=ub)
def main(out):
    assert N==82 and len(U)==57 and len(B)==25 and abs(S-9.535533905932754)<1e-12
    assert e>.55363 and np.sum(abs(P1[:,2])>.1)==26
    P0=held()
    result=dict(pins=pins,source_width=S,material=W,incumbent_scalar=L,
                released=M0.tolist(),support_bound=chain(P1),
                shoulder_lp_side=e,arms={})
    for name,Q in [('held',P0),('broken',P1)]:
        slots=[[.5,W/2+.5,0.]];sizes=[.62975]
        if name=='broken':
            slots.append(q[82].tolist());sizes.append(.55363)
        arm=audit(out/name,Q,W,slots,sizes)
        arm['pocket_uv_degrees']=np.c_[Q[M0,:2]@R,np.rad2deg(Q[M0,2])].tolist()
        arm['tilted']=int(np.sum(abs(Q[:,2])>.1))
        arm['extra_side_global_upper']=.631
        arm['cover']=integer_cover(Q,rational(Q),int(F(".631")*K),int(F("9.629757648632")*K))
        assert arm['cover'] is not None
        result['arms'][name]=arm
    result['joint_bound']=cap(out,P0,P1)
    result['status']='STOP: 82, no 83'
    path=out/'receipt.json'
    path.write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(sha(path),round(process_time()-tick,3),'CPU seconds')
    print(result['joint_bound'])
    for k,v in result['arms'].items():print(k,v['verification']['side'],v['min_gap'])
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

