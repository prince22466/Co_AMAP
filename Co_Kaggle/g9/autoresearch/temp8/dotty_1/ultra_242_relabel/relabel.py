"""Finite two-source count gate with independently mobile true squares."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import milp,linprog,Bounds,LinearConstraint
from scipy.sparse import coo_array,csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate,fold
from ..ultra_58_crop.crop import BASE

L=15.99995
EPS=2.2e-7
RADIUS=(.045,.085,.145)
OFFSET=((0.,0.),(.12,-.08),(-.12,.08),(.18,.18),(-.18,-.18))
PAIRS=((240,239),(240,238),(239,238),(240,240))

def around(P,L):
    Q=P.copy();V=verts(Q).reshape(-1,2)
    Q[:,:2]-=.5*(V.max(axis=0)+V.min(axis=0))
    Q[:,:2]*=1+1.25e-7
    Q[:,:2]+=L/2
    return Q

def support(a):return np.abs(np.cos(a))+np.abs(np.sin(a))

def twist(P,L,j,d):
    a=j%4*np.pi/2
    Q=P.copy();c,s=np.cos(a),np.sin(a)
    Q[:,:2]=(Q[:,:2]-.5*L)@np.array([[c,s],[-s,c]])
    Q[:,2]+=a
    if j//4:Q[:,0]*=-1;Q[:,2]*=-1
    Q[:,:2]+=.5*L+np.asarray(d)
    return Q

def box(P,L,r):
    h=hv(P)[:,None]
    return np.maximum(P[:,:2]-r,h-EPS),np.minimum(P[:,:2]+r,L-h+EPS)

def columns(P,keys):
    i,j=keys
    a=P[i,2];b=P[j,2];H=np.stack((a,a+np.pi/2,b,b+np.pi/2),axis=1)
    U=np.stack((np.cos(H),np.sin(H)),axis=2)
    R=.5*(1+support(a-b))
    return U,R

def robust(P,lo,hi,i,j):
    U,R=columns(P,(i,j))
    a=lo[j]-hi[i];b=hi[j]-lo[i]
    # A true upper absolute projection is max over corners, not
    # a sum of independent abs upper bounds for the whole interval.
    x=np.maximum(U*a[:,None,:],U*b[:,None,:]).sum(axis=2)
    y=-np.minimum(U*a[:,None,:],U*b[:,None,:]).sum(axis=2)
    M=np.maximum(x,y).max(axis=1)-R
    return M

def near_pairs(A,B,r):
    X=cKDTree(A[:,:2]).query_ball_tree(cKDTree(B[:,:2]),np.sqrt(2)*(1+2*r)+3*EPS)
    i=np.repeat(np.arange(len(A)),list(map(len,X)))
    j=np.concatenate(X).astype(int)
    return i,j

def max_indep(n,m,i,j):
    if not len(i):return n+m
    X=csr_matrix((np.ones(len(i)),(i,j)),shape=(n,m))
    y=maximum_bipartite_matching(X,perm_type='column')
    return n+m-int(np.sum(y>=0))

def graph_for(A,B,L,r):
    a,b=box(A,L,r);c,d=box(B,L,r)
    ai=np.all(b-a>=-EPS,axis=1)
    bj=np.all(d-c>=-EPS,axis=1)
    A=A[ai];B=B[bj];a=a[ai];b=b[ai];c=c[bj];d=d[bj]
    P=np.r_[A,B];lo=np.r_[a,c];hi=np.r_[b,d]
    n,m=len(A),len(B)
    i,j=near_pairs(A,B,r);J=j+n
    M=robust(P,lo,hi,i,J)
    depth=-sat_pairs(P,P,i,J)
    E=M<-4*EPS
    static_inside=(np.min(verts(P),axis=(1,2))>=0)&(np.max(verts(P),axis=(1,2))<=L)
    idxA=np.cumsum(static_inside[:n])-1;idxB=np.cumsum(static_inside[n:])-1
    ok=(depth>-EPS)&(static_inside[i])&(static_inside[J])
    fixed=max_indep(int(np.sum(static_inside[:n])),int(np.sum(static_inside[n:])),
                    idxA[i[ok]],idxB[j[ok]])
    room=max_indep(n,m,i[E],j[E])
    d1=dict(size=[n,m],forced_conflicts=int(np.sum(E)),nominal_count=fixed,mobile_cap=room,
            uncertain=int(np.sum(~E&(depth>EPS))))
    return d1,P,lo,hi,i,J,E,depth

def choose(n,graph,r,target,seed,cuts=()):
    # A mixed occupancy with few real overlaps is the starting
    # hypothesis; feasibility is decided SEPARATELY below.
    rec,P,L0,H0,I,J,E,D=graph
    nn=len(P)
    nc=np.flatnonzero(~E&(D>-EPS))
    f=np.flatnonzero(E)
    rows=[];rhs=[]
    for k in f:
        rows.append(([int(I[k]),int(J[k])],[1.,1.]));rhs.append(1.)
    for v,k in enumerate(nc):
        rows.append(([int(I[k]),int(J[k]),nn+v],[1.,1.,-1.]));rhs.append(1.)
    for q in cuts:
        rows.append((list(q),[1.]*len(q)));rhs.append(len(q)-1.)
    rows.append((np.arange(nn).tolist(),np.ones(nn).tolist()));rhs.append(target)
    rows.append((np.arange(nn).tolist(),(-np.ones(nn)).tolist()));rhs.append(-target)
    # Force some genuinely mixed labels, not just diluted copies of
    # a single configuration if the requested count equals one parent.
    both=min(16,target//10)
    rows.append((list(range(n)),[-1.]*n));rhs.append(-both)
    rows.append((list(range(n,nn)),[-1.]*(nn-n)));rhs.append(-both)
    i=[];j=[];x=[]
    for k,(a,b) in enumerate(rows):
        i.extend([k]*len(a));j.extend(a);x.extend(b)
    M=coo_array((x,(i,j)),shape=(len(rows),nn+len(nc))).tocsc()
    g=np.random.default_rng(seed)
    obj=np.r_[g.uniform(0.,2.2e-4,nn)+np.r_[np.zeros(n),np.full(nn-n,2.4e-4 if seed%2 else 0.)],
              .035+np.maximum(0.,D[nc])*(1. if seed%3 else .65)]
    T=milp(obj,integrality=np.ones(len(obj)),bounds=Bounds(0,1.),
           constraints=LinearConstraint(M,-np.inf,rhs),options=dict(time_limit=.72,mip_rel_gap=0.))
    if T.x is None:return None,dict(status=int(T.status),message=str(T.message))
    sel=np.flatnonzero(T.x[:nn]>.5);assert len(sel)==target
    return sel,dict(status=int(T.status),message=str(T.message),objective=float(T.fun),
                    mixed_count=[int(np.sum(sel<n)),int(np.sum(sel>=n))])

def physical(P,lo,hi,L,r,limit=1.5):
    n=len(P)
    hw=hv(P)[:,None]
    lo=np.maximum(lo,hw+2*EPS);hi=np.minimum(hi,L-hw-2*EPS)
    if np.any(hi<lo):return None,dict(status='wall')
    ij=cKDTree(P[:,:2]).query_pairs(np.sqrt(2)*(1+2*r)+2*EPS,output_type='ndarray')
    i,j=ij.T;U,R=columns(P,(i,j));R+=4*EPS
    V=np.concatenate((U,-U),axis=1)
    low=lo[j]-hi[i];high=hi[j]-lo[i]
    A0=np.minimum(V*low[:,None,:],V*high[:,None,:]).sum(axis=2)
    B0=np.maximum(V*low[:,None,:],V*high[:,None,:]).sum(axis=2)
    possible=(B0>=R[:,None]);always=(A0>=R[:,None])
    hard=[];rhs=[];amb=[];brhs=[]
    fixed=[];frhs=[];extra=0
    for k,(a,b) in enumerate(ij):
        if np.any(always[k]):continue
        X=np.flatnonzero(possible[k])
        if not len(X):return None,dict(status='forced_pair',pair=[int(a),int(b)])
        U0=V[k,X];R0=R[k]
        J=[2*a,2*a+1,2*b,2*b+1]
        def vec(z):return [z[0],z[1],-z[0],-z[1]]
        # Fixed-normal LP first, full alternatives only if necessary.
        best=U0[np.argmax(U0@(P[b,:2]-P[a,:2]))]
        fixed.append((J,vec(best)));frhs.append(-R0)
        if len(X)==1:
            hard.append((J,vec(U0[0])));rhs.append(-R0)
        else:
            gap=R0-A0[k,X]+6*EPS
            js=[]
            for l,t in enumerate(U0):
                p=2*n+extra;extra+=1;js.append(p)
                amb.append((J+[p],vec(t)+[gap[l]]));brhs.append(gap[l]-R0)
            amb.append((js,[-1.]*len(js)));brhs.append(-1.)
    def matrix(rows,size):
        i=[];j=[];x=[]
        for k,(a,b) in enumerate(rows):
            i.extend([k]*len(a));j.extend(a);x.extend(b)
        return coo_array((x,(i,j)),shape=(len(rows),size)).tocsc()
    a=linprog(np.zeros(2*n),A_ub=matrix(fixed,2*n),b_ub=frhs,
              bounds=list(zip(lo.ravel(),hi.ravel())),method='highs')
    z0=dict(lp_status=int(a.status),alternatives=extra,nontrivial_pairs=len(fixed))
    if a.success:
        z=a.x;z0['status']='fixed_SAT'
    else:
        z=milp(np.zeros(2*n+extra),integrality=np.r_[np.zeros(2*n),np.ones(extra)],
               bounds=Bounds(np.r_[lo.ravel(),np.zeros(extra)],np.r_[hi.ravel(),np.ones(extra)]),
               constraints=LinearConstraint(matrix(hard+amb,2*n+extra),-np.inf,rhs+brhs),
               options=dict(time_limit=limit,mip_rel_gap=0.))
        if z.x is None:
            z0.update(status='disjunctive',mip_status=int(z.status),message=str(z.message))
            return None,z0
        z=z.x[:2*n];z0['status']='switched_SAT'
    Q=P.copy();Q[:,:2]=z.reshape(-1,2);W=verts(Q)
    z0.update(max_motion=float(np.max(abs(Q[:,:2]-P[:,:2]))),
              moved=int(np.sum(np.max(abs(Q[:,:2]-P[:,:2]),axis=1)>1.e-4)),
              gap=intra(Q),points_min=float(W.min()),points_max=float(W.max()))
    if z0['gap']<2*EPS or W.min()<0 or W.max()>L:
        z0['status']='physical_guard';return None,z0
    return Q,z0

def control(out):
    L=3.16
    K=np.array([[.575+i*1.00001,.575+j*1.00001,0.] for i in range(3) for j in range(3)])
    A=K.copy();B=K.copy()
    A[:,0]+=.045;B[:,0]-=.045
    A=np.delete(A,6,axis=0);B=np.delete(B,0,axis=0)
    G=graph_for(A,B,L,.06)
    d,P,lo,hi,*_=G
    assert d['nominal_count']==8 and d['mobile_cap']>=9
    sel,q=choose(d['size'][0],G,.06,9,92)
    if sel is None:
        # Positive local control needs at least one label from each
        # input set, not the production 16-label minimum.
        raise RuntimeError(q)
    Q,z=physical(P[sel],lo[sel],hi[sel],L,.06,limit=2.)
    assert Q is not None,z
    return dict(graph=d,selection=q,motion=z,witness=validate(out,Q,9,L))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--attempts',type=int,default=16)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    b=Path('submission_13.csv')
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:around(np.asarray(p,float),L) for n,p in groups(b) if n in (238,239,240)}
    own=out/'own';own.mkdir(exist_ok=True)
    R=dict(official=V20,baseline=BASE,width=L,control=control(out),own=validate(own,D[240],240,L),
           preflight=[],records=[],best=None)
    launch=[]
    for a,b in PAIRS:
        for j,d,r in itertools.product(range(8),OFFSET,RADIUS):
            if a==b and j==0 and d==(0.,0.):continue
            B=twist(D[b],L,j,d);G=graph_for(D[a],B,L,r);info=G[0]
            key=dict(donors=[a,b],d4=j,shift=d,radius=r)
            R['preflight'].append(key|info)
            if info['mobile_cap']>=242:launch.append((key,info))
    (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
    print('preflight',len(R['preflight']),len(launch),max(q['mobile_cap'] for q in R['preflight']),flush=True)
    # First prioritize actual no-motion density and low mobility, with
    # quotas to avoid spending all the physical budget on one alignment.
    launch.sort(key=lambda t:(-t[1]['nominal_count'],t[0]['radius'],t[1]['uncertain'],
                              -t[1]['mobile_cap'],t[0]['d4']))
    tested=0;counts={}
    for key,info in launch:
        a,b=key['donors'];j=key['d4'];d=key['shift'];r=key['radius']
        quota=(a,b,j)
        if counts.get(quota,0)>=2:continue
        counts[quota]=counts.get(quota,0)+1
        G=graph_for(D[a],twist(D[b],L,j,d),L,r)
        n=G[0]['size'][0];P,lo,hi=G[1:4]
        for k in (242,241,240):
            sel,x=choose(n,G,r,k,221242+3*tested+k)
            row=key|dict(target=k,preflight=info,selection=x)
            if sel is not None:
                p,z=physical(P[sel],lo[sel],hi[sel],L,r)
                row['physical']=z
                if p is not None:
                    folder=out/f'physical_{tested}_{k}';folder.mkdir(exist_ok=True)
                    v=validate(folder,p,len(p),L);v['path']=f'{folder.name}/{v["file"]}'
                    row['witness']=v
                    if R['best'] is None or k>R['best']['n'] or k==R['best']['n'] and v['side']<R['best']['side']:
                        R['best']=v
            R['records'].append(row)
            (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
            print(tested,key,k,row.get('physical'),flush=True)
            if 'witness' in row:
                if k==242:return
                break
        tested+=1
        if tested>=args.attempts:break

if __name__=='__main__':main()
