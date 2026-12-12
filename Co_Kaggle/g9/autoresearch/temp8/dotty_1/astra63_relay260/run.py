"""A paid two-grain interface recoupling, held control and 9-for-8 rejection test."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=16.628520939839933
L=16.633520939839933
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='259'])
A[:,:2]-=verts(A).min((0,1))
np.set_printoptions(precision=7,suppress=True,linewidth=150)
N=len(A)
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
U=np.flatnonzero(abs(A[:,2])<.1)
B=np.flatnonzero(abs(A[:,2])>=.1)
S=verts(A).max()
R=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2);V=A[:,:2]@R
g=1.+2e-7;pad=1e-6
D=W-S*g-2*pad
def held():
    P=A.copy()
    P[:,:2]=A[:,:2]*g+pad
    P[40:59,:2]+=D
    P[U,:2]+=(A[U,:2]>11.2)*D
    return P
def saddle():
    P=held()
    P[165]=[9.76,10.891,P[37,2]]
    P[111]=[10.797,11.948,P[40,2]]
    return P
M=np.array([165,37,38,39,111,40,41,42])
from scipy.optimize import linprog,minimize
from scipy.sparse import coo_matrix
def group(P,q=None,w=W,rad=.24,opt=False,trace=0,gap=2e-7):
    n=len(P)
    co=np.cos(P[:,2]);si=np.sin(P[:,2]);hs=.5*(abs(co)+abs(si))
    ix=np.arange(n)
    pairs=cKDTree(P[:,:2]).query_pairs(1.415+2*np.sqrt(2)*rad,output_type='ndarray')
    i,j=pairs.T
    vec=P[j,:2]-P[i,:2]
    a=P[i,2];b=P[j,2]
    AN=np.stack([a,a+np.pi/2,b,b+np.pi/2],1);R=np.stack([np.cos(AN),np.sin(AN)],2)
    pr=np.einsum('iab,ib->ia',R,vec)
    R*=np.sign(pr[:,:,None])
    pr=abs(pr)
    C=(np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    H=.5*(1+C)
    M=np.argmax(pr,1)
    # variable x,y = displacement. last var is W increase or entrant reduction.
    dat=[];rows=[];cols=[];bb=[];names=[]
    def add(c,d,rhs,name):
        rows.extend([len(bb)]*len(c));cols.extend(c);dat.extend(d);bb.append(rhs);names.append(name)
    for k in range(len(P)):
        for t in (0,1):
            add([2*k+t,2*n],[-1.,-hs[k] if k in q else 0],P[k,t]-hs[k]-gap,('lo',k,t))
            add([2*k+t,2*n],[1.,-hs[k] if k in q else (-1. if not q else 0.)],w-P[k,t]-hs[k]-gap,('hi',k,t))
    for k,(u,v)in enumerate(pairs):
        m=M[k]
        g=pr[k,m]-H[k]-gap
        if g>2.83*rad:continue
        x,y=R[k,m]
        z=(1. if u in q else 0.)*(.5 if m<2 else .5*C[k])+(1. if v in q else 0.)*(.5 if m>=2 else .5*C[k])
        add([2*u,2*u+1,2*v,2*v+1,2*n],[x,y,-x,-y,-z],g,('pair',u,v,m))
    Mx=coo_matrix((dat,(rows,cols)),shape=(len(bb),2*n+1)).tocsr()
    c=np.zeros(2*n+1);c[-1]=1.
    res=linprog(c,Mx,bb,bounds=[(-rad,rad)]*(2*n)+[(0,1.3)],options={'threads':1,'presolve':False})
    if not res.success: print('fail',res.message);return None,None
    T=P.copy();T[:,:2]+=res.x[:-1].reshape(-1,2)
    if trace:
        for i in np.flatnonzero(abs(res.ineqlin.marginals)>1e-7):
            typ,v,t,*a=names[i]
            print(typ,v,t if typ=='pair'else t,a,round(res.ineqlin.marginals[i],4))
    return res.x[-1],T
def trial(P,Q,T,eta,free,step=.015,dist=.035,gap=2.5e-7,term=.0001):
    # Fixed face normals are re-selected after every accepted step.
    # Avoid absolute-value derivative at like angles by taking signed vertex inequalities.
    n=len(P)
    co=np.cos(P[:,2]);si=np.sin(P[:,2]);hs=.5*(abs(co)+abs(si))
    pairs=cKDTree(P[:,:2]).query_pairs(1.415+2*np.sqrt(2)*dist,output_type='ndarray')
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
    dat=[];rows=[];cols=[];bb=[]
    def add(c,d,rhs):
        rows.extend([len(bb)]*len(c));cols.extend(c);dat.extend(d);bb.append(rhs)
    for k in range(n):
        for t in (0,1):
            if min(P[k,t],W-P[k,t])>.8:continue
            for sign in (-1,1):
                h=.5*(co[k]+sign*si[k]);dh=.5*(sign*co[k]-si[k])
                if h<hs[k]-.04:continue
                add([3*k+t,3*k+2],[-1.,dh],P[k,t]-h-gap)
                add([3*k+t,3*k+2],[1.,dh],W-P[k,t]-h-gap)
    for k,(u,v)in enumerate(pairs):
        m=M[k]
        g=pr[k,m]-H[k]-gap
        if g>2.83*dist+4*step:continue
        x,y=axes[k,m]
        z=0. if u not in Q and v not in Q else (.5 if (u in Q)==(m<2) else .5*C[k])
        DA=x*vec[k,1]-y*vec[k,0]
        if u not in free and v not in free:
            add([3*u,3*u+1,3*v,3*v+1,3*n],[x,y,-x,-y,-z],g)
            continue
        cv=np.cos(a[k]-b[k]);sv=np.sin(a[k]-b[k])
        for sc in ([np.sign(cv)]if abs(cv)>.04 else[-1,1]):
            for ss in ([np.sign(sv)]if abs(sv)>.04 else[-1,1]):
                r=.5*(sc*cv+ss*sv)
                h=.5*(-sc*sv+ss*cv)
                add([3*u,3*u+1,3*v,3*v+1,3*n,3*u+2,3*v+2],
                  [x,y,-x,-y,-z,h-DA*(m<2),-h-DA*(m>=2)],pr[k,m]-.5-r-gap)
    # Penalize absolute step lengths to keep the released contacts local.
    q=3*n+1
    for i in range(3*n):
        add([i,q+i],[1.,-1.],0.)
        add([i,q+i],[-1.,-1.],0.)
    Mx=coo_matrix((dat,(rows,cols)),shape=(len(bb),q+3*n)).tocsr()
    c=np.zeros(q+3*n);c[q-1]=1.;c[q:]=term
    bounds=[]
    for i in range(n):
        bounds.extend([(-dist,dist)]*2)
        r=P[i,2]-T[i,2];mx=.21
        bounds.append((max(-step,-mx-r),min(step,mx-r)) if i in free else (0.,0.))
    bounds+=[(0,1.3)]+[(0.,.5)]*(3*n)
    res=linprog(c,Mx,bb,bounds=bounds,options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-9})
    if not res.success: print('fail',res.message);return None,None
    T1=P+res.x[:3*n].reshape(-1,3)
    return res.x[3*n],T1
def walk(log):
    G={165,111}
    free=set([*range(31,49),165,111,120,121,108,166,175,170,174,162,161,114])
    star=saddle()
    e,p=group(star,G)
    for i in range(7):
        e1,t=trial(p,G,star,e,free)
        if e1 is None:break
        e2,x=group(t,G)
        log.append([e,e1,e2])
        if e2 is None:break
        if e2<1e-9:return x
        if e2>e+1.e-6:break
        if abs(e2-e)<1e-7:break
        e,p=e2,t
    raise AssertionError('the predeclared seven steps did not restore both unit roles')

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
def cover(P,H,g,box,dirs=True,limit=300000):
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

def outer(P,rad=.005,side=16.63353,n=384):
    H=np.delete(P,M,0)
    x=(np.arange(n)+.5)*side/n
    p=np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2)
    ids=cKDTree(H[:,:2]).query(p,k=5)[1]
    d=p[:,None,:]-H[ids,:2]
    c=np.cos(H[ids,2]);s=np.sin(H[ids,2])
    d1=np.maximum(0,abs(c*d[:,:,0]+s*d[:,:,1])-.5)**2+np.maximum(0,abs(-s*d[:,:,0]+c*d[:,:,1])-.5)**2
    k=((np.minimum(p,side-p).min(1)+.5*side/n>=.5-1e-8)&(d1.min(1)>=(.5-1.415*rad-.708*side/n-1.e-8)**2))
    q=p[k]@R
    return q.min(0)-.708*side/n,q.max(0)+.708*side/n,int(k.sum())
def reach(P,step=.015,no=36,cut=15.29,rad=.005):
 # All 251 fixed poses may erode by .005 at each face. First trap the
 # retained center windows globally, then resolve arbitrary spin in each.
 a0,b0,count=outer(P,rad)
 assert all(a0>[14.1,-1.45]) and all(b0<[16.5,2.85])
 regions=[]
 assert no%2==0 and abs(step-.015)<1e-12 and cut==15.29
 H=np.delete(P,M,0)
 u=cut+(np.arange(-round(1.25/step),round(1.25/step))+.5)*step;v=np.arange(-1.5,2.92,step)
 a=np.stack(np.meshgrid(u,v),axis=-1).reshape(-1,2)
 p=a@R
 h=cKDTree(H[:,:2]).query(p,k=6)[1]
 d=H[h,:2]-p[:,None,:];q=H[h,2];c=np.cos(q);s=np.sin(q)
 proj=np.maximum(abs(c*d[:,:,0]+s*d[:,:,1]),abs(-s*d[:,:,0]+c*d[:,:,1]))
 zz=abs(d@R).max(2)
 C=abs(np.cos(q-np.pi/4))+abs(np.sin(q-np.pi/4))
 zz1=np.min(np.maximum((2*proj-1)/C,2*zz-C),axis=1)
 L=np.flatnonzero(zz1>.70-step*1.5-2.83*rad)
 th=np.pi/4/no;size=1/(1+th)
 hits=[]
 for j in range(no):
    y=-np.pi/4+(2*j+1)*th
    t=y+np.pi/4
    c1,s1=np.cos(t),np.sin(t)
    v=d[L]
    pr=np.maximum(abs(c1*v[:,:,0]+s1*v[:,:,1]),abs(-s1*v[:,:,0]+c1*v[:,:,1]))
    C1=abs(np.cos(q[L]-t))+abs(np.sin(q[L]-t))
    z1=np.min(np.maximum((2*proj[L]-1+step*1.415+2*rad)/C1,2*pr-(1-2*rad)*C1+step*1.415),axis=1)
    ok=L[z1>=size-1e-8]
    for x in np.unique(a[ok,0]):
        v0=a[ok[a[ok,0]==x],1]
        iv=np.split(v0,np.where(np.diff(v0)>1.01*step)[0]+1)
        hits.append([x,-y,iv[0][0]-step*.5,iv[-1][-1]+step*.5,iv])
 Mivs=[[(x[0]-step*.5,x[-1]+step*.5) for x in h[-1]]for h in hits]
 hits=np.array([h[:-1]for h in hits])
 for row in [0,1]:
    A=hits[hits[:,0]<cut]if row==0 else hits[hits[:,0]>cut]
    u,t,lo,hi=A.T
    ixs=np.flatnonzero(hits[:,0]<cut if row==0 else hits[:,0]>cut)
    lanes=[len(u)]
    assert u.max()-u.min()+step<size-1e-8
    def lift(x,i):
        for l,h in Mivs[i]:
            if x<h+1e-8:return max(x,l)
        return 1e6
    du=u[None,:]-u[:,None]
    dv=t[None,:]-t[:,None]
    base=.5*size*(1+abs(np.cos(dv))+abs(np.sin(dv)))
    pp=np.full(du.shape,1000.)
    for ax in [t,t[:,None]]:
        for beta in [ax,ax+np.pi/2]:
            c=np.cos(beta)*np.sign(np.sin(beta));r=np.abs(np.sin(beta))
            pp=np.minimum(pp,(base-c*du-abs(c)*step)/r)
    pp=np.maximum(pp,np.sqrt(np.maximum(0.,1-(abs(du)+step)**2)))
    z=lo.copy()
    # A follower must move by at least pp in positive v. Use also
    # the full circular inradius before relaxing all non-adjacent pairs.
    for k in range(2,6):
        w=z[:,None]+pp-1e-8
        z=np.maximum(lo,w.min(0))
        fifth=float((z-hi).min())
        z=np.array([lift(x,i)for x,i in zip(z,ixs)])
        lanes.append(int(np.count_nonzero(z<1e5)))
    assert lanes[-2]>0 and lanes[-1]==0 and fifth>.01
    regions.append(dict(uv_span=[float(u.min()-step*.5),float(u.max()+step*.5)],
                        states_after_k=lanes,min_last_overrun=fifth))
 return dict(remaining=len(H),erode_each_face=rad,outer_width=16.63353,
             coarse_survivors=count,coarse_uv_bounds=[a0.tolist(),b0.tolist()],step=step,
             angle_bins=no,proxy_side=size,cut=cut,lanes=regions,max_replacements=8)


def main(out):
    assert len(A)==259 and len(U)==200 and abs(S-16.59001643923007)<1.e-12
    log=[]
    p0=held();p1=walk(log)
    assert len(log)==7 and abs(log[-1][-1])<1e-9
    raw=saddle()
    ii,jj=np.triu_indices(259,1)
    g=sat_pairs(raw,raw,ii,jj)
    bad=np.flatnonzero(g<0)
    assert len(bad)==5
    e,x=group(raw,{165,111})
    mid=audit(out/'first',np.delete(x,[165,111],axis=0),W,x[[165,111]], [.9672,.9672])
    r=dict(pins=pins,source_width=S,material=W,incumbent_scalar=L,
           released_roles=M.tolist(),initial_raw_clashes=np.c_[ii[bad],jj[bad],g[bad]].tolist(),
           first_lp_gauge=1-e,first_257=mid,deficit_steps=log,
           changed_bearings_1e_4=np.flatnonzero(abs(p1[:,2]-p0[:,2])>1e-4).tolist(),
           changed_poses_1e_4=int(np.sum(np.max(abs(p1-p0),axis=1)>1.e-4)),
           arms={})
    for name,p,x0,low,high in [('held',p0,[10.2973769,11.3247112,0.],.568,'.569'),
                              ('paid',p1,[.2799516,2.3092758,0.],.5596,'.56')]:
        # Only optimize a diagnostic size *against the finished fixed host*.
        opt=minimize(lambda x:-gauge(p,x),x0,method='Nelder-Mead',
                     options=dict(maxiter=600,xatol=1.e-10,fatol=1.e-10))
        assert -opt.fun>low+1.e-6
        arm=audit(out/name,p,W,[opt.x],[low])
        arm['major_tilts']=int(np.count_nonzero(abs(p[:,2])>.1))
        arm['junction_uv_deg']=np.c_[p[M,:2]@R,np.rad2deg(p[M,2])].tolist()
        arm['single_upper']=float(high)
        arm['single_cover']=cover(p,rational(p),int(F(high)*K),int(F("16.62852093984")*K),True)
        assert arm['single_cover'] is not None
        arm['all_eight_released']=reach(p)
        r['arms'][name]=arm
    r['gate']='STOP: 259 not 260'
    path=out/'receipt.json'
    path.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(sha(path),r['gate'],round(process_time()-tick,3),'CPU seconds')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)

