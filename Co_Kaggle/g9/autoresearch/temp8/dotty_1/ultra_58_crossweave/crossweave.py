"""n58 crossed turning defects with optional exact two-support stitches."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from scipy.spatial import cKDTree
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate,fold

PAD=7e-7
EPS=2e-7
WIDTHS=(7.99995,7.98)
SEEDS=((0,0),(.39,.09),(.60,-.34),(.78,.32),(.84,.72),
       (.98,-.65),(.20,-.77),(.45,-1.03),(.05,-.38),(.62,.18))
CROSS=(18.,25.,32.,38.,44.)
KINK=(-17.,-8.,0.,8.,17.)
ARC=(-14.,0.,14.)
ARMS=((0,1,2,3),(0,2,1,3),(1,3,0,2))
COMP=(15.,-15.,25.,-25.,35.,-35.,45.)

def support(a):return np.abs(np.cos(a))+np.abs(np.sin(a))
def fcp(a):return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
def graph(A,B):
    if not len(A) or not len(B):return np.empty((len(A),len(B)))
    i,j=np.array(list(itertools.product(range(len(A)),range(len(B)))),int).T
    return sat_pairs(A,B,i,j).reshape(len(A),len(B))

def directional(P,a,b):
    # First true contact in direction b from the old center. The forbidden
    # Minkowski polygon facets are exactly the two squares' normal pairs.
    ax=np.array([P[2],P[2]+np.pi/2,a,a+np.pi/2])
    r=.5*(1+support(P[2]-a));u=fcp(b)[0]
    dist=float(np.min(r/np.maximum(np.abs(np.cos(ax-b)),1e-14)))
    return np.r_[P[:2]+(dist+2*PAD)*u,a]

def inside(P,L):
    h=hv(P)
    return np.all(P[:,:2]>=h[:,None]+PAD,axis=1)&np.all(P[:,:2]<=L-h[:,None]-PAD,axis=1)

def core(L,tag):
    ri,ai,bi,ki,cu,oi=tag
    a0=CROSS[ai];b0=CROSS[bi];k=KINK[ki];curl=ARC[cu]
    p0=np.r_[L/2+np.array(SEEDS[ri]),np.deg2rad(.5*(a0+b0)+.3*k)]
    P=[p0];arms=[[] for _ in range(4)];edges=[]
    for arm in ARMS[oi]:
        p=p0;i0=0
        for t in range(6):
            w=(-1.)**arm
            # The two defects cross on perpendicular rays but have
            # independent marching bearings and staggered curvature.
            a=np.deg2rad(w*(a0 if arm%2==0 else b0)+k*np.sin(.9*(t+1))+
                         .35*k*((arm>=2)-.5))
            ray=np.deg2rad(45.+90.*arm+curl*np.sin(.59*(t+1)+.52*(arm%2))+
                            w*.53*k*np.sin(.83*t))
            q=directional(p,a,ray)
            if not inside(q[None,:],L)[0]:break
            if np.min(graph(np.array(P),q[None,:]))<PAD*.25:break
            edges.append((i0,len(P),arm,t));arms[arm].append(len(P))
            i0=len(P);P.append(q);p=q
    if sum(bool(r) for r in arms)<4 or min(map(len,arms))<2:return None
    A=np.array(P);assert intra(A)>2e-8
    return A,edges,[len(r) for r in arms]

def companion(P,edges,L,limit=96):
    # Intersect two actual nonparallel separating support lines. A member
    # of this pool physically touches two adjacent arm tiles and is
    # collision-free against every core tile, not a phase-grid candidate.
    W=[];tags=[]
    az=np.deg2rad(COMP)
    for i,j,arm,k in edges:
        if k not in (0,1,2,4):continue
        X,Y=P[i],P[j]
        for a in az:
            B=np.r_[fcp(X[2]),-fcp(X[2]),fcp(a),-fcp(a)]
            C=np.r_[fcp(Y[2]),-fcp(Y[2]),fcp(a),-fcp(a)]
            h1=.5*(1+support(X[2]-a))+PAD
            h2=.5*(1+support(Y[2]-a))+PAD
            U=np.repeat(B,len(C),axis=0);V=np.tile(C,(len(B),1))
            delta=U[:,0]*V[:,1]-U[:,1]*V[:,0];ix=abs(delta)>.16
            U,V,delta=U[ix],V[ix],delta[ix]
            c1=U@X[:2]+h1;c2=V@Y[:2]+h2
            Q=np.c_[(V[:,1]*c1-U[:,1]*c2)/delta,
                    (-V[:,0]*c1+U[:,0]*c2)/delta,np.full(len(U),a)]
            Q=Q[inside(Q,L)]
            if not len(Q):continue
            R=graph(P,Q)
            ok=(R.min(axis=0)>PAD*.3)&(R[i]<PAD*4)&(R[j]<PAD*4)
            for q in Q[ok]:
                W.append(q);tags.append([i,j,arm,int(round(np.rad2deg(a)))])
    if not W:return np.empty((0,3)),[]
    W=np.array(W)
    _,ix=np.unique(W.round(8),axis=0,return_index=True);ix=np.sort(ix)[:limit]
    return W[ix],[tags[i] for i in ix]

def strikes(L):
    d=.5*(1+L/8);return .5*(L-6*d)+d*np.arange(7)

def marker(P,L):
    X=strikes(L);M=np.array(list(itertools.product(X,X)))
    d=M[:,None,:]-P[None,:,:2]
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    r=np.maximum(np.abs(d[:,:,0]*c+d[:,:,1]*s),np.abs(d[:,:,0]*s-d[:,:,1]*c))
    return r.T<.5-2*EPS

def credit(P):
    h=support(fold(P[:,2]))
    return float(np.sum((h-1)/(h+1)))

def cap(P,L):
    return min(len(P)+49-int(np.any(marker(P,L),axis=0).sum()),
               int(np.floor(7*L+credit(P)+5*EPS)))

def crude_capacity(P,Q,L):
    # Relaxed count: each stitch may be selected freely but can only help
    # the relaxed objective once; retain its actual bearing in chord budget.
    return min(len(P)+len(Q)+49-int(np.any(marker(P,L),axis=0).sum()),
               int(np.floor(7*L+credit(P)+credit(Q)+5*EPS)))

def axis_bank(P,L,rich=False,wall=False):
    # Unit centers touching certain actual Minkowski faces as well as an
    # independently placed 2-D regular reservoir. Not an upper bound.
    f=L-7-8*PAD
    a=.5+np.arange(7)*(1+PAD)
    shift=np.array([PAD,.071,.15,.25,.35,.47,.58,.72,.84,.93]) if rich else np.array([PAD,.14,.29,.45,.62,.78,.92])
    shift=np.r_[shift[shift<=f],f]
    X=(a[:,None]+shift[None,:]).ravel()
    Q=np.c_[np.array(list(itertools.product(X,X))),np.zeros(len(X)**2)]
    if not rich:
        return Q,shift
    # For a pair of boundary features, collect intersection centers at
    # true active SAT support equations; no need to have a shared phase.
    near=cKDTree(P[:,:2]).query_pairs(2.6,output_type='ndarray')
    sites=[]
    for i,j in near:
        a,b=P[i],P[j]
        A=np.r_[fcp(a[2]),-fcp(a[2]),fcp(0),-fcp(0)]
        B=np.r_[fcp(b[2]),-fcp(b[2]),fcp(0),-fcp(0)]
        U=np.repeat(A,len(B),axis=0);V=np.tile(B,(len(A),1))
        det=U[:,0]*V[:,1]-U[:,1]*V[:,0];ok=abs(det)>.14
        U,V,det=U[ok],V[ok],det[ok]
        c1=U@a[:2]+.5*(1+support(a[2]))+PAD
        c2=V@b[:2]+.5*(1+support(b[2]))+PAD
        z=np.c_[(V[:,1]*c1-U[:,1]*c2)/det,(-V[:,0]*c1+U[:,0]*c2)/det]
        for q in z[np.all((z>.5+PAD)&(z<L-.5-PAD),axis=1)]:
            if min(np.linalg.norm(q-a[:2]),np.linalg.norm(q-b[:2]))<1.6:sites.append(q)
    if sites:
        Q=np.r_[Q,np.c_[np.array(sites),np.zeros(len(sites))]]
    _,i=np.unique(Q.round(7),axis=0,return_index=True)
    return Q[np.sort(i)],shift

def slice_matrix(P,X,axis):
    a=fold(P[:,2]);s=np.sin(a);c=np.cos(a);h=.5*(c+s)
    z=np.abs(np.asarray(X)[:,None]-P[None,:,axis])
    bent=np.divide(h[None,:]-z,(c*s)[None,:],out=np.zeros_like(z),where=s[None,:]>1e-12)
    clipped=np.minimum(np.maximum(0.,bent),1/c[None,:])
    return np.maximum(0.,np.where(s[None,:]>1e-12,clipped,z<.5-2*EPS)-2*EPS)

def subset(P,Q,L,tag):
    # Optional actual overlapping stitches solved jointly against marker
    # slots. MILP dual bound is guarded only if finite; otherwise keep a
    # weaker necessary bound, never label timeout an infeasibility.
    A=marker(P,L).any(axis=0)
    B=marker(Q,L)[:,~A]
    n=len(Q);f=B.shape[1];m=n+f
    rr,ss=np.nonzero(np.triu(graph(Q,Q)<-EPS,k=1))
    u,v=np.nonzero(B)
    j1=np.r_[rr,u];j2=np.r_[ss,n+v];r=np.arange(len(j1))
    M=coo_array((np.ones(2*len(r)),(np.r_[r,r],np.r_[j1,j2])),shape=(len(r),m)).toarray()
    X=strikes(L);M0=np.array(list(itertools.product(range(7),repeat=2)))[~A]
    cuts=[];cb=[]
    for ax in (0,1):
        sq=slice_matrix(Q,X,ax);sp=slice_matrix(P,X,ax).sum(axis=1)
        for k in range(7):
            cuts.append(np.r_[sq[k],(M0[:,ax]==k).astype(float)]);cb.append(L-sp[k]+8*EPS)
    h=support(fold(Q[:,2]))
    cuts.append(np.r_[1.-(h-1)/(h+1),np.ones(f)])
    cb.append(7*L+credit(P)-len(P)+8*EPS)
    A0=np.r_[M,np.asarray(cuts)]
    rhs=np.r_[np.ones(len(r)),np.array(cb)]
    res=milp(-np.ones(m),integrality=np.ones(m),bounds=Bounds(0,1),
             constraints=LinearConstraint(A0,-np.inf,rhs),
             options=dict(time_limit=.28,mip_rel_gap=0.))
    selected=[] if res.x is None else np.flatnonzero(res.x[:n]>.5).tolist()
    # Relaxed collision guard cannot authorize retaining borderline SAT.
    best=[]
    for j in selected:
        if not best or np.min(graph(Q[best],Q[[j]]))>EPS:best.append(j)
    dual=getattr(res,'mip_dual_bound',None)
    cap=len(P)+min(n+f,int(np.floor(-dual+3e-6))) if dual is not None and np.isfinite(dual) else len(P)+n+f
    return best,cap,len(r),dict(message=str(res.message),solver_status=int(res.status),
                                dual=None if dual is None or not np.isfinite(dual) else float(dual))

def fast_axis(P,L,shift):
    # Independently assign both phase components per staircase block.
    # This is a physical baseline only; the true cover bound allows ANY
    # continuous upright centers.
    g=.5+np.arange(7)*(1+PAD)
    Z=[]
    for a,b in itertools.product(shift,repeat=2):
        X=np.array(list(itertools.product(g+a,g+b)))
        Z.append(np.c_[X,np.zeros(len(X))])
    Q=np.concatenate(Z)
    ok=(graph(P,Q)>EPS).all(axis=0).reshape(len(Z),49)
    k=int(ok.sum(axis=1).argmax());R=Z[k][ok[k]]
    return np.r_[P,R]

def greedy_axis(P,L,ntries,tag,budget=650):
    Q,_=axis_bank(P,L,rich=True)
    Q=Q[(graph(P,Q)>EPS).all(axis=0)]
    if not len(Q):return P
    near=cKDTree(Q[:,:2]).query_pairs(np.sqrt(2.)+EPS,output_type='ndarray')
    hit=near[(np.abs(Q[near[:,0],:2]-Q[near[:,1],:2])<1+EPS).all(axis=1)]
    n=len(Q);edges=np.eye(n,dtype=bool);edges[hit[:,0],hit[:,1]]=True;edges[hit[:,1],hit[:,0]]=True
    degree=edges.sum(axis=1)
    rng=np.random.default_rng(tag);best=[]
    for k in range(ntries):
        v=np.ones(n,dtype=bool);S=[]
        score=degree+rng.uniform(-7.,7.,n) if k%4 else rng.uniform(0.,max(2,n),n)
        for j in np.argsort(score):
            if v[j]:S.append(int(j));v[edges[j]]=False
        if len(S)>len(best):best=S
    # A local 1->2 replacement; recompute true adjacency every accepted move.
    for _ in range(18):
        A=edges[:,best];r=A.sum(axis=1);extended=False
        for j,s in enumerate(best):
            U=np.flatnonzero((r==1)&A[:,j]&(np.arange(n)!=s))
            if len(U)<2:continue
            m=np.argwhere(np.triu(~edges[np.ix_(U,U)],1))
            if len(m):
                a,b=m[0];best[j]=int(U[a]);best.append(int(U[b]))
                extended=True;break
        if not extended:break
    R=np.r_[P,Q[best]]
    assert intra(R)>2e-8
    return R

def planted(out):
    # The n52 staircase control here is regenerated from exact positions,
    # not read from S13. It is not a production arm and has no crossing.
    u=np.sqrt(.5);L=7+u
    left=[(.5+i,L-.5-j,0.) for j in range(6) for i in range(6-j)]
    right=[(L-.5-j,.5+i,0.) for j in range(6) for i in range(6-j)]
    corn=[(.5,.5,0.),(L-.5,L-.5,0.)]
    x=3.5+u*np.arange(-3,5)
    P=np.array(left+right+corn+[(a,a,np.pi/4) for a in x])
    P[:,:2]*=1+3e-7
    return validate(out,P,len(P),L+1e-5)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    positive=planted(out)
    result=dict(v20=V20,target=58,preflight=[],preflight_control=positive)
    # Deterministic covering sample balances all pose controls; no
    # incumbent coordinates and no target screen-dependent resampling.
    tags=list(itertools.product(range(len(SEEDS)),range(len(CROSS)),range(len(CROSS)),
                                range(len(KINK)),range(len(ARC)),range(len(ARMS))))
    rng=np.random.default_rng(9058)
    keys=rng.permutation(len(tags))[:500]
    for L in WIDTHS:
        rows=[];P0=[]
        for k in keys:
            tag=tags[k];R=core(L,tag)
            if R is None:continue
            P,ed,arms=R
            # Banking optional two-contact probes only after achieving
            # actual four-way material with >8 tilted units.
            P0.append((len(P),P,ed,arms,tag))
        # Tag thinning before optional geometry prevents many equivalent
        # short-arm bodies from consuming the full CPU budget.
        P0.sort(key=lambda t:(-t[0],max(t[3])-min(t[3]),t[4]))
        for z,(_,P,ed,arms,tag) in enumerate(P0[:112]):
            Q,J=companion(P,ed,L,limit=88)
            C0=crude_capacity(P,Q,L)
            selected,C1,edges,reason=subset(P,Q,L,tag)
            C1=min(C0,C1)
            R=np.r_[P,Q[selected]]
            assert intra(R)>2e-8 and inside(R,L).all()
            record=dict(tag=tag,arms=arms,body=len(P),stitches=len(Q),chosen=len(selected),
                     cost_edges=edges,bound=C1,bound_relaxation=C0,provenance=reason,optional=Q.tolist(),body_poses=P.tolist(),
                     body_marker_cap=cap(P,L),chosen_marker_cap=cap(R,L),
                     poses=R.tolist())
            rows.append((record,P,R))
            if z%16==0:print(L,z,len(P),len(Q),C1,len(R),flush=True)
        record=dict(width=L,n_designs=len(P0),preflight=len(rows),strongest_cap=max(r[0]['bound'] for r in rows),
                    records=[r[0] for r in rows],finalists=[])
        result['preflight'].append(record)
        (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
        rows.sort(key=lambda r:(-r[0]['chosen_marker_cap'],-r[0]['bound'],-len(r[2])))
        best=None
        for z,(s,P,R) in enumerate(rows[:24]):
            _,h=axis_bank(R,L)
            A=fast_axis(R,L,h);B=greedy_axis(R,L,18,1141+z)
            W=A if len(A)>len(B) else B
            # The unstitched cross material is the matched contact-topology control.
            C=fast_axis(P,L,h);D=greedy_axis(P,L,12,1141+z)
            U=C if len(C)>len(D) else D
            record['finalists'].append(dict(tag=s['tag'],stitched=len(W),unstitched=len(U),
                                   tilted=len(R),bound=s['bound'],chosen_cap=s['chosen_marker_cap']))
            if best is None or len(W)>len(best):
                best=W;record['strongest_physical']=validate(out,W,len(W),L)
            print('actual',L,z,len(W),len(U),s['bound'],flush=True)
        (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')

if __name__=='__main__':main()
