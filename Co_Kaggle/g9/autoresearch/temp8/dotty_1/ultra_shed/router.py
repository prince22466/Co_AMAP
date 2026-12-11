"""Connected/routed rational grains: exact cell blocker alternatives and constructive axis mixing."""
import argparse, itertools, json, math, time
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from ..ultra_exchange.multi_exchange import gate
from ..vacancy_relax import check, repair_uniform

EPS=1.5e-8
BL=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
def angle(p,q):
    a=math.atan2(p,q);c,s=math.cos(a),math.sin(a)
    return a,np.array([[c,s],[-s,c]]),(.5*(abs(c)+abs(s)))
def lattice(L,a,p,q,phase):
    _,R,h=angle(p,q)
    s=math.ceil(L)+2
    ij=np.array(list(itertools.product(range(-s,s+1),repeat=2)),dtype=int)
    xy=(ij+np.array(phase))@R
    m=np.max(abs(xy),axis=1)<L/2-h+2e-10
    return xy[m],ij[m]
def marks(L,phase=(0.,0.)):
    k=math.floor(L);z=np.arange(k)-(k-1)/2
    return np.array(list(itertools.product(z,z)))+phase
def normals(a):
    c,s=math.cos(a),math.sin(a);U=np.array([[c,s],[-s,c]])
    N=np.r_[BL,U,-U]
    W=.5*(np.sum(abs(N),axis=1)+np.sum(abs(N@U.T),axis=1))
    return N,W
def contains(x,tilts,N,W,tol=EPS):
    if not len(tilts):return np.zeros((len(x),0),bool)
    return np.max((x[:,None,:]-tilts[None,:,:])@N.T-W,axis=2)<-tol
def in_cell(M,L,tilts,N,W,detail=False):
    lo=np.maximum(M-.5,-L/2+.5);hi=np.minimum(M+.5,L/2-.5)
    if min(hi-lo)<-1e-10:return [],[],0
    dif=np.maximum(np.maximum(lo[None,:]-tilts,tilts-hi[None,:]),0.)
    nei=np.flatnonzero(np.max(dif,axis=1)<=max(W)+3e-8)
    local=tilts[nei];D0=local@N.T+W
    loW=hi@np.minimum(N,0).T+lo@np.maximum(N,0).T
    hiW=hi@np.maximum(N,0).T+lo@np.minimum(N,0).T
    use=(D0>=loW-2*EPS)&(D0<=hiW+2*EPS)
    J,WID=np.where(use)
    W0=np.r_[hi[0],-lo[0],hi[1],-lo[1],D0[J,WID]]
    F=np.r_[BL,N[WID]]
    i,j=np.triu_indices(len(F),1)
    den=F[i,0]*F[j,1]-F[i,1]*F[j,0]
    m=abs(den)>2e-10;i,j,den=i[m],j[m],den[m]
    z=np.c_[(W0[i]*F[j,1]-F[i,1]*W0[j])/den,(F[i,0]*W0[j]-W0[i]*F[j,0])/den]
    z=np.r_[z,M[None,:]]
    z=z[np.all((z>=lo-2*EPS)&(z<=hi+2*EPS),axis=1)]
    z=np.clip(np.unique(np.round(z,11),axis=0),lo,hi)
    bl=contains(z,local,N,W)
    groups={}
    for i,pat in enumerate(bl):groups.setdefault(tuple(nei[pat]),[]).append(z[i])
    minimal=[]
    for pat,v in sorted(groups.items(),key=lambda x:len(x[0])):
        P=set(pat)
        if any(set(q).issubset(P) for q in minimal):continue
        minimal.append(pat)
    # Constructive bank deliberately includes endpoints spread across distinct
    # minimal blocker alternatives, in addition to the baseline grid center.
    poses=[]
    for pat in minimal:
        x=np.array(groups[pat]);ref=x.mean(axis=0)
        ids=[int(np.argmin(np.sum(abs(x-M),axis=1))),
             int(np.argmin(np.sum(abs(x-ref),axis=1)))]
        for t in ((1,1),(1,-1),(-1,1),(-1,-1)):
            ids.append(int(np.argmin(x@np.array(t))))
        poses.extend(x[np.unique(ids)])
        poses.append(ref)
    poses.append(np.clip(M,lo,hi))
    return minimal,poses,(dict(nei=nei,z=z,blocked=bl) if detail else len(z))

def router(P,nT,seconds):
    # An empty blocker pattern allows one axis tile at this marker
    # unconditionally in the upper-bound model (axis-axis collisions ignored).
    offset=sum(len(a)==1 and not a[0] for a in P)
    R=[];C=[];V=[];upper=[]
    def add(cols,vals):
        r=len(upper);upper.append(1.)
        R.extend([r]*len(cols));C.extend(cols);V.extend(vals)
    nv=nT
    for m in P:
        if not m or (len(m)==1 and not m[0]):continue
        ids=[]
        for z in m:
            u=nv;nv+=1;ids.append(u)
            for x in z:add([u,int(x)],[1.,1.])
        add(ids,[1.]*len(ids))
    A=coo_matrix((V,(R,C)),shape=(len(upper),nv)).tocsc()
    out=milp(-np.ones(nv),integrality=np.ones(nv),bounds=Bounds(0.,1.),
             constraints=LinearConstraint(A,-np.inf,upper),
             options=dict(time_limit=seconds,mip_rel_gap=0.))
    dual=getattr(out,'mip_dual_bound',None)
    r=dict(offset=offset,status=int(out.status),upper=(None if dual is None else offset+math.floor(-dual+1e-6)),incumbent=(None if out.x is None else offset+int(np.sum(out.x>.5))),variables=nv,rows=len(upper),node_count=getattr(out,'mip_node_count',None))
    return r,(None if out.x is None else out.x[:nT]>.5)
def sync_edges(xy,tilts,N,W):
    A=cKDTree(xy);B=cKDTree(tilts)
    e=A.sparse_distance_matrix(B,1.42,output_type='coo_matrix')
    i,j=e.row,e.col
    hit=np.max((xy[i]-tilts[j])@N.T-W,axis=1)<-3e-10
    return i[hit],j[hit]
def greedy(L,a,tilts,xy,N,W,router_z,seed):
    xy=np.unique(np.round(xy,9),axis=0)
    xy=xy[np.max(abs(xy),axis=1)<L/2-.5+1e-8]
    nx=len(xy);nt=len(tilts)
    i,j=cKDTree(xy).query_pairs(1.415,output_type='ndarray').T
    hit=np.max(abs(xy[i]-xy[j]),axis=1)<1-3e-10
    it,jt=sync_edges(xy,tilts,N,W)
    left=np.r_[i[hit],it];right=np.r_[j[hit],jt+nx]
    S=coo_matrix((np.ones(len(left)*2),(np.r_[left,right],np.r_[right,left])),shape=(nx+nt,nx+nt)).tocsr()
    deg=np.diff(S.indptr)
    best=[]
    rng=np.random.default_rng(seed)
    b=[1.,-.6]
    for amp,bias in itertools.product((.2,.7,1.5),(0.,1.4,-1.7)):
        for t in range(5):
            biasA=np.r_[np.zeros(nx),np.full(nt,bias)]
            if router_z is not None and t in (1,3):biasA[nx:]-=(router_z.astype(float)-.5)*2.
            seq=np.argsort(np.log1p(deg)+amp*rng.gumbel(size=nx+nt)+biasA,kind='stable')
            dead=np.zeros(nx+nt,dtype=bool);keep=[]
            for x in seq:
                if dead[x]:continue
                keep.append(x);i0,i1=S.indptr[x:x+2];dead[S.indices[i0:i1]]=True
            if len(keep)>len(best):best=keep
    keep=np.array(best);m=keep<nx
    p=np.r_[np.c_[xy[keep[m]],np.zeros(sum(m))],np.c_[tilts[keep[~m]-nx],np.full(np.sum(~m),a)]]
    return p,keep[~m]-nx

def exact(P,fn):
    r,w=check(repair_uniform(P)[0]);assert r and w,(len(P),w)
    return dict(n=len(P),side=w,route=gate(fn,len(P),r))
def dims(ij):
    P={tuple(x) for x in ij.tolist()}
    comps=[]
    while P:
        first=P.pop();stack=[first]
        for x,y in stack:
            for v in [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]:
                if v in P:P.remove(v);stack.append(v)
        comps.append(len(stack))
    return sorted(comps,reverse=True)
def experiment(n,L,ratio,phase,time_limit,root,idx):
    p,q=ratio;aa,_,_=angle(p,q);T,ij=lattice(L,aa,p,q,phase);F,H=normals(aa)
    P=[];C=[];vertices=0
    for m in marks(L):
        pat,w,z=in_cell(m,L,T,F,H);P.append(pat);C.extend(w);vertices+=z
    M,zz=router(P,len(T),time_limit)
    r,ids=greedy(L,aa,T,np.asarray(C),F,H,zz,n*782+idx)
    spec=dict(target=n,L=L,ratio=ratio,phase=phase,tilted_bank=len(T),arrangement_vertices=vertices,marker_patterns=sum(map(len,P)),bound=M,constructive=len(r),tilted_components=dims(ij[ids]))
    spec['conditional_offer']=None
    if len(r)>=n:
        spec['conditional_offer']=exact(r[:n],root/f'candidate_{n}_{idx}.csv')
    return spec,r
def control(o):
    L=2+1/math.sqrt(2)+2e-6
    m,w=experiment(5,L,(1,1),(0.,0.),3.,o,991)
    assert m['bound']['upper']==5 and m['constructive']>=5,(m,w)
    r=exact(w,o/'baseline5.csv')
    # Non-rectangular planted L-shaped tilted core, plus an explicitly
    # separated positive axis corner. No archive geometry.
    aa,R,hh=angle(1,1)
    q=np.c_[np.array([[0.,0.],[1,0],[0,1]])@R+.35,np.full(3,aa)]
    q1=np.r_[q,[[-1.28,-1.28,0.]]]
    return dict(diagonal=r,nonrect_l=exact(q1,o/'l_control.csv'),router=m)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--seconds',type=float,default=2.8)
    a.add_argument('--phase',choices=['pilot','full'],default='pilot')
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    R=dict(control=control(o),records=[],best={})
    starts=[((1,1),(0.,0.)),((1,1),(.48,.12)),((2,3),(0.,0.)),((2,3),(.50,.50)),((1,2),(0.,0.)),((3,4),(.31,.17)),((4,5),(.18,.50)),((1,3),(.50,.10))]
    if args.phase=='full':starts.extend([((1,1),(.51,.49)),((1,2),(.38,.47)),((4,5),(.46,.19)),((5,6),(.27,.40))])
    for n,L in ((344,18.9906),(384,19.988)):
        for i,(rat,ph) in enumerate(starts):
            spec,p=experiment(n,L,rat,ph,args.seconds,o,i)
            print(n,i,rat,'router',spec['bound'],'count',spec['constructive'],'tilts',spec['tilted_components'],flush=True)
            if str(n) not in R['best'] or spec['constructive']>R['best'][str(n)]['count']:
                R['best'][str(n)]=dict(count=spec['constructive'],exact=exact(p,o/f'best_{n}.csv'),trial=i)
            R['records'].append(spec)
            (o/'receipt.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':main()
