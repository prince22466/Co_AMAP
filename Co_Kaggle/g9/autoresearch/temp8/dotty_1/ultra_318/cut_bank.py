"""Adaptive min-cut certificates over every subset of fixed donor-free tilt racks."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_array,csr_array
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree
from .strike import N,E,ANGLES,rack,fold,sat_pairs,flow,standard,chrom,nail,mark_free

CASES=[
    (17.9844,'single45',((45.,(0.,0.),False),)),
    (17.9844,'single_slip18',((math.degrees(math.atan(1./3)),(.19,.43),True),)),
    (17.9844,'dual_45_m29',((45.,(0.,0.),False),(-29.,(.19,.43),True))),
    (17.99995,'dual_45_m29',((45.,(0.,0.),False),(-29.,(.19,.43),True))),
]
DOLLAR=200000
def chord_matrix(p,X,axis):
    t=fold(p[:,2]);s=np.sin(t);c=np.cos(t);h=.5*(c+s)
    z=abs(np.asarray(X)[:,None]-p[None,:,axis])
    return np.minimum(np.maximum(0.,(h-z)/(c*s)),(1./c)[None,:])

def contains(p,X,Y):
    Q=np.array(np.meshgrid(X,Y,indexing='ij')).reshape(2,-1).T
    if not len(Q):return np.zeros(len(p),dtype=int)
    d=Q[:,None,:]-p[None,:,:2]
    c=np.cos(p[:,2]);s=np.sin(p[:,2])
    u=d[:,:,0]*c+d[:,:,1]*s;v=-d[:,:,0]*s+d[:,:,1]*c
    return (np.maximum(abs(u),abs(v))<.5-2*E).sum(axis=0)

def mincut(q,X,Y,L,scale_floors):
    nx=len(X);ny=len(Y);T=nx+ny+1
    shx=L-chord_matrix(q,X,0).sum(axis=1)
    shy=L-chord_matrix(q,Y,1).sum(axis=1)
    if scale_floors:
        shx=np.floor(shx+3*E);shy=np.floor(shy+3*E)
    u=np.zeros((T+1,T+1),dtype=np.int32)
    u[0,1:1+nx]=np.floor(np.maximum(0,shx)*DOLLAR+1e-8).astype(int)
    u[1:1+nx,1+nx:T]=DOLLAR*mark_free(q,X,Y)
    u[1+nx:T,T]=np.floor(np.maximum(0,shy)*DOLLAR+1e-8).astype(int)
    res=maximum_flow(csr_array(u),0,T)
    residual=u-res.flow.toarray()
    frontier=[0];seen={0}
    while frontier:
        a=frontier.pop()
        for b in np.flatnonzero(residual[a]>0):
            if b not in seen:seen.add(b);frontier.append(b)
    assert T not in seen
    R=np.array([i+1 in seen for i in range(nx)])
    C=np.array([i+nx+1 in seen for i in range(ny)])
    return R,C

def certificate_cut(P,L,X,Y,R,C):
    # This cut is valid globally over allowable subsets; it is not the
    # cut value at the incumbent reused as a constant.
    coef=chord_matrix(P,X[~R],0).sum(axis=0)+chord_matrix(P,Y[C],1).sum(axis=0)+contains(P,X[R],Y[~C])
    # Round slice coefficients down by an explicit allowance and RHS up.
    corr=2e-7*(int((~R).sum())+int(C.sum()))
    coef=np.maximum(0.,coef-corr)
    right=float((int((~R).sum())+int(C.sum()))*L+int(R.sum())*int((~C).sum())+2e-7)
    return coef,right

def run(L,mode,bank_dims):
    P=np.r_[*(rack(L,a,p,s) for a,p,s in bank_dims)]
    S=len(P)
    ij=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=ij.T;bad=sat_pairs(P,P,i,j)<-1e-8;i,j=i[bad],j[bad]
    conflicts=len(i);rows=list(zip(zip(map(int,i),map(int,j)),[(1.,1.)]*conflicts,[1.]*conflicts))
    X=standard(L);sig=set();cutlog=[]
    def add(X,Y,R,C,label):
        c,B=certificate_cut(P,L,X,Y,R,C)
        key=(tuple(c.round(7)),round(B,7))
        if key in sig:return False
        sig.add(key)
        J=np.flatnonzero(c>1e-12)
        rows.append((tuple([*J,S]),tuple([*c[J],1.]),B))
        cutlog.append(dict(label=label,X=X.tolist(),Y=Y.tolist(),Rx=R.astype(int).tolist(),
                           Cy=C.astype(int).tolist(),rhs=B))
        return True
    for R,C,label in [(1,0,'markers'),(0,0,'xlines'),(1,1,'ylines')]:
        add(X,X,np.full(len(X),bool(R)),np.full(len(X),bool(C)),label)
    rows.append((tuple(range(S+1)),tuple([1.]*(S+1)),L*L+2e-7))
    records=[]
    for k in range(5):
        rr=[];cc=[];vals=[];rhs=[]
        for i,(J,V,B) in enumerate(rows):
            rr.extend([i]*len(J));cc.extend(J);vals.extend(V);rhs.append(B)
        op=milp(-np.ones(S+1),integrality=np.ones(S+1),bounds=Bounds(np.zeros(S+1),np.r_[np.ones(S),289]),
            constraints=LinearConstraint(coo_array((vals,(rr,cc)),shape=(len(rows),S+1)).tocsc(),-np.inf,rhs),
            options=dict(time_limit=2.2,mip_rel_gap=0.))
        db=getattr(op,'mip_dual_bound',None)
        r=dict(iteration=k,chosen=None,status=int(op.status),bound=None if db is None else float(-db),cuts=len(cutlog),
               objective=None if op.x is None else float(-op.fun),added=0)
        if op.x is not None:
            ids=np.flatnonzero(op.x[:-1]>.5);q=P[ids]
            r['chosen']=ids.tolist();r['tilt_count']=len(q);r['axis_claim']=int(round(op.x[-1]))
            if len(q):
                chx,_=chrom(q,L,0);chy,_=chrom(q,L,1)
                nx,_=nail(q,X,L,0);ny,_=nail(q,nx,L,1)
                trials={}
                for j,(xx,yy) in enumerate(((X,X),(chx,chy),(nx,ny),(chx,X),(X,chy))):
                    z=flow(q,xx,yy,L)
                    trials[str(j)]=len(q)+z['bound']
                    for exact_floor in (False,True):
                        R,C=mincut(q,xx,yy,L,exact_floor)
                        r['added']+=int(add(xx,yy,R,C,f'{k}/{j}/{int(exact_floor)}'))
                r['conditioned_bound']=min(trials.values());r['conditioned_trials']=trials
                r['selected_tilt_pose']=q.tolist() if r['conditioned_bound']>=N else None
        records.append(r)
        print(L,mode,k,r['status'],r['objective'],r['bound'],r.get('conditioned_bound'),r['added'],flush=True)
        if r['bound'] is not None and r['bound']<N-2e-6:break
        if not r['added']:break
    return dict(L=L,mode=mode,bank=bank_dims,size=S,tilted_conflict_pairs=conflicts,records=records,cut_log=cutlog)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    records=[]
    for L,mode,bank in CASES:
        records.append(run(L,mode,bank))
        (args.out/'report.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
