"""Finite S13 full-unit collar: paid releases, exact geometric detector, no fitted poses."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product,combinations
from pathlib import Path
import hashlib,json,math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree, ConvexHull
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n318_campaign.projection import PIN,SIDES
from autoresearch.common.score_official import load_sides,file_hash
from .calibrate import frame_rows

DONORS=(104,182)
TARGET={104:(125,127),182:(209,211)}
REGISTER=((.50,.50),(.35,.65))
ANG=np.array([0.,-.19,.19,-.37,.37,-.59,.59,math.pi/4])
PAD=1e-6
SG=4e-8
GAP=6e-7
NOTCH=.87
NOM=50
SEC=7.
DIR=((1,False),(0,True),(1,True),(0,False))
CORNERS=((0,3),(0,1),(1,2),(2,3))
LOCAL_CORNER=np.array([(False,False),(True,False),(True,True),(False,True)])
SQUARE=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])

def R(x):
    return np.array([[math.cos(x),math.sin(x)],[-math.sin(x),math.cos(x)]])

def audit_rows(z,raw):
    d=routes(z,raw)
    assert all(t['side']for t in d.values())
    return d

def hulls(P,a):
    X=SQUARE@R(a)
    out=[]
    for p in P:
        Y=SQUARE@R(p[2])
        A=(X[:,None,:]+Y[None,:,:]).reshape((-1,2))
        H=ConvexHull(A)
        out.append(A[H.vertices]+p[:2])
    return out

def blocked(P,Q,edge_guard=SG):
    # signed SAT legal margin for fixed true units for all source × seat pairs.
    z=Q[:,None,:2]-P[None,:,:2]
    c,s=np.cos(P[:,2]),np.sin(P[:,2])
    C,S=np.cos(Q[:,2])[:,None],np.sin(Q[:,2])[:,None]
    a=np.maximum(abs(z[:,:,0]*c+z[:,:,1]*s),abs(z[:,:,1]*c-z[:,:,0]*s))
    b=np.maximum(abs(z[:,:,0]*C+z[:,:,1]*S),abs(z[:,:,1]*C-z[:,:,0]*S))
    T=P[None,:,2]-Q[:,None,2]
    h=.5*(1+abs(np.sin(T))+abs(np.cos(T)))
    return np.maximum(a,b)-h < edge_guard

def sidecross(Q,lo,hi):
    h=.5*(abs(np.cos(Q[:,2]))+abs(np.sin(Q[:,2])))
    Z=np.zeros((len(Q),4),dtype=bool)
    for s,(k,high)in enumerate(DIR):
        b=hi[k]if high else lo[k]
        Z[:,s]=abs(Q[:,k]-b)<h-.023
    return Z

def side_tag(lo,hi,Q,H):
    c=np.full(len(Q),-1)
    for i,(l,r)in enumerate(CORNERS):c[H[:,l]&H[:,r]]=4+i
    C=np.empty((len(Q),4))
    for j,(k,high)in enumerate(DIR):C[:,j]=abs(Q[:,k]-(hi[k]if high else lo[k]))
    v=np.argmin(C,axis=1);i=np.arange(len(Q))
    c[(c<0)&H[i,v]]=v[(c<0)&H[i,v]]
    return c.astype(int)

def candidates(P,L,lo,hi,soft):
    valid=[];T=[]
    tilts=set(round(float(v),7)for v in wrap(P[:,2]) if abs(v)>.12)
    tilt=sorted(tilts,key=lambda a: (float(np.min(abs(wrap(P[:,2]-a)))),abs(a)))[:4]
    angles=np.unique(np.r_[ANG,tilt])
    for a in angles:
        O=hulls(P,a)
        h=.5*(abs(math.cos(a))+abs(math.sin(a)))
        for s,(k,hi_dir) in enumerate(DIR):
            w=L if hi_dir else 0.
            spans=[.0,.085,.17,.265]
            for m in spans:
                z=w+(-1 if hi_dir else 1)*(h+PAD+m)
                t=[h+PAD,L-h-PAD]
                for shift in (.0,.19,.38,.57,.76):
                    t.extend(np.arange(h+PAD+shift,L-h-PAD+.002,.96))
                for V in O:
                    U=np.roll(V,-1,axis=0)
                    q1,q2=V[:,k],U[:,k]
                    ok=((q1<z)&(q2>=z))|((q2<z)&(q1>=z))
                    v=V[ok,1-k]+(z-q1[ok])/(q2[ok]-q1[ok])*(U[ok,1-k]-V[ok,1-k])
                    for j in v:
                        t.extend([j-GAP,j+GAP])
                t=np.asarray(t)
                t=t[(t>=h+PAD)&(t<=L-h-PAD)]
                xy=np.empty((len(t),3));xy[:,k]=z;xy[:,1-k]=t;xy[:,2]=a
                valid.append(xy)
    G=np.unique(np.round(np.concatenate(valid),10),axis=0)
    H=sidecross(G,lo,hi);sector=side_tag(lo,hi,G,H)
    use=sector>=0;G,H,sector=G[use],H[use],sector[use]
    V=np.concatenate([blocked(P,G[j:j+256])for j in range(0,len(G),256)],axis=0)
    late=V[:,soft].sum(1)
    good=(~V[:,~soft].any(1))&(late<=4)
    B=[G[good],sector[good],late[good]]
    G,se,la=B
    keep=[]
    for k in range(8):
        U=np.flatnonzero(se==k)
        if not len(U):continue
        # Round spatial micro-bins first; candidates still retain their
        # actual analytic pose. Moderately displaced options are not removed
        # just because a neighboring pure-axis candidate pays fewer moves.
        xx=G[U];K=np.c_[np.round(xx[:,:2]/.19),np.round(xx[:,2]/.17)]
        a=np.lexsort((np.arange(len(U)),abs(xx[:,2])*.14,la[U]));S=set()
        V=[]
        for i in a:
            key=tuple(K[i]); 
            if key in S:continue
            S.add(key);V.append(int(U[i]))
        # Interleave samples across physical longitudinal sub-bins before
        # applying the common per-sector limit.
        axis=1-DIR[k%4][0] if k<4 else 0
        g={}
        for i in V:g.setdefault(int(np.floor(G[i,axis]/.40)),[]).append(i)
        J=[]
        for step in range(max(map(len,g.values()),default=0)):
            for j in sorted(g):
                if step<len(g[j]):J.append(g[j][step])
            if len(J)>=NOM:break
        keep.extend(J[:NOM])
    Z=np.array(keep,dtype=int)
    C=G[Z];T=blocked(P,C)
    return C,se[Z],T,dict(angles=angles.tolist(),generated=int(len(use)),cross_boundary=int(use.sum()),passed_exact_support_candidates=len(G),
                       tested_bank_counts=np.bincount(se[Z],minlength=8).tolist(),retained_per_sector=NOM)

def pair_edges(P):
    i,j=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray').T
    if not len(i):return np.empty((0,2),dtype=int),np.empty(0)
    z=P[j,:2]-P[i,:2];a,b=P[i,2],P[j,2]
    def proj(t):
        c,s=np.cos(t),np.sin(t)
        return np.maximum(abs(c*z[:,0]+s*z[:,1]),abs(-s*z[:,0]+c*z[:,1]))
    h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    return np.c_[i,j],np.maximum(proj(a),proj(b))-h

def cycle(C,tag,lo,hi):
    E,V=pair_edges(C)
    E=E[V<=.095]
    J={i:set()for i in range(len(C))}
    for a,b in E:J[a].add(int(b));J[b].add(int(a))
    legs=[];reachable=[]
    cross=sidecross(C,lo,hi)
    for s,(axis,high)in enumerate(DIR):
        a,b=((4,5),(5,6),(6,7),(7,4))[s]
        sources=set(np.flatnonzero(tag==a).tolist()); ends=set(np.flatnonzero(tag==b).tolist())
        allowed=set(np.flatnonzero(cross[:,s]).tolist())
        r={}
        for i in sorted(sources & allowed):
            todo=[i];seen={i}
            while todo:
                x=todo.pop()
                for v in J[x]&allowed:
                    if v not in seen:seen.add(v);todo.append(v)
            r[i]=seen&ends
        reachable.append(r)
        legs.append(dict(side=s,crossing_units=len(allowed),source_count=len(sources),destination_count=len(ends),closed=bool(any(r.values()))))
    # One single anchor per corner must participate in both neighboring legs.
    closed=None
    for a0,b0,c0,d0 in product(*(sorted(x)for x in reachable)):
        if b0 in reachable[0][a0] and c0 in reachable[1][b0] and d0 in reachable[2][c0] and a0 in reachable[3][d0]:
            closed=[a0,b0,c0,d0];break
    return legs,closed

def cover(N,E):
    A=[set()for _ in range(N)]
    for i,j in E:A[i].add(int(j));A[j].add(int(i))
    rem=set(range(N));S=[]
    while rem:
        i=max(rem,key=lambda m:(len(A[m]&rem),-m))
        C=[i];rem.remove(i);R=A[i]&rem
        while R:
            k=max(R,key=lambda m:(len(A[m]&R),-m));C.append(k);rem.remove(k);R&=A[k]
        for a,b in combinations(C,2):assert b in A[a]
        S.append(C)
    assert sorted(x for C in S for x in C)==list(range(N))
    return S

def solve(P,C,tag,paid,soft,lo,hi,arm):
    core=P[~soft];ring=P[soft];off=len(ring)
    obst=paid[:,soft]
    if arm=='independent':
        # No cross-quadrant spending of donor labels in the comparator:
        # each new seat may displace only original tiles in its own corner.
        mid=(lo+hi)/2
        q=(C[:,:2]>=mid).astype(int);r=(ring[:,:2]>=mid).astype(int)
        cut=(q[:,None,:]!=r[None,:,:]).any(2)
        allowed=~(cut&obst).any(1)
        C,tag,obst=C[allowed],tag[allowed],obst[allowed]
    E,g=pair_edges(C)
    ch=E[g<SG]
    ia,ib=np.nonzero(obst);over=np.c_[ib,ia+off]
    E=np.r_[ch+off,over];v=len(ring)+len(C)
    bank_cover=cover(v,E)
    raw_a,raw_b=np.nonzero(blocked(ring,C,edge_guard=-1e-8))
    strong_edges=np.r_[ch[g[g<SG]<-1e-8]+off,np.c_[raw_b,raw_a+off]]
    strong_cover=cover(v,strong_edges)
    physical_bound=len(core)+len(strong_cover)
    use=[];low=[];high=[]
    for q in bank_cover:
        if len(q)>1:use.append(q);low.append(-np.inf);high.append(1.)
    for i,j in E:use.append((i,j));low.append(-np.inf);high.append(1.)
    closure=[]
    if arm=='joint':
        for s in range(8):
            I=np.flatnonzero(tag==s)
            closure.append(int(len(I)))
            if not len(I):
                return dict(arm=arm,capacity_with_contact_cycle=None,finite_clique_upper=len(core)+len(bank_cover),physical_overlap_only_clique_upper=physical_bound,
                            bank=len(C),corner_side_stationarity_support=closure,error='no crossing candidate for a required side/corner'),None
            use.append(list(I+off));low.append(1.);high.append(np.inf)
    ind=np.array([i for i,g in enumerate(use)for _ in g],dtype=int)
    col=np.array([int(t)for g in use for t in g],dtype=int)
    L=coo_matrix((np.ones(len(ind)),(ind,col)),shape=(len(use),v)).tocsc()
    # Do not use the historical fragile presolver and do not treat an
    # ambiguous timeout as proof; geometric clique cover is separate.
    cost=-np.ones(v)
    ans=milp(cost,integrality=np.ones(v),bounds=Bounds(0.,1.),
             constraints=[LinearConstraint(L,np.asarray(low),np.asarray(high))],
             options={'time_limit':SEC,'presolve':False,'mip_rel_gap':0.,'threads':1})
    rec=dict(arm=arm,solver_status=int(ans.status),message=ans.message,
            finite_clique_upper=len(core)+len(bank_cover),physical_overlap_only_clique_upper=physical_bound,bank=len(C),exact_finite_payload='clique cover of optional old and new seats; overlap-only threshold −1e-8 ignores enforced numerical guard',
            corner_side_stationarity_support=closure,
            optimizer_upper=None if getattr(ans,'mip_dual_bound',None) is None else float(len(core)-ans.mip_dual_bound))
    if ans.x is None:return rec,None
    take=np.rint(ans.x).astype(bool);S=L@take
    assert (S>=np.asarray(low)).all()and(S<=np.asarray(high)).all()and not (take[E[:,0]]&take[E[:,1]]).any()
    Q=np.r_[core,ring[take[:off]],C[take[off:]]]
    assert len(Q)==len(core)+take.sum()
    legs,anchor=cycle(C[take[off:]],tag[take[off:]],lo,hi)
    _,g=gaps(Q);assert g.max(initial=0.)<2e-8
    rec.update(actual_count=len(Q),outer_retained=int(take[:off].sum()),core_count=len(core),
        actual_paid_removed=int(off-take[:off].sum()),selected_new=int(take[off:].sum()),
        legs=legs,shared_corner_anchors=anchor,all_four_legs_validated=anchor is not None)
    return rec,Q

def evaluate(P,reg,W):
    B=np.array(bounds(P));size=B[2:]-B[:2]
    p=P.copy();p[:,:2]+=np.array(reg)*(W-size)-B[:2]
    b=np.array(bounds(p));lo,hi=b.reshape(2,2)
    T=p[:,:2];ext=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
    soft=np.min(np.c_[T-lo[None,:]-ext[:,None],hi[None,:]-T-ext[:,None]],axis=1)<=NOTCH
    C,tag,paid,d=candidates(p,W,lo,hi,soft)
    R=[]
    for arm in ('independent','joint'):
        q,A=solve(p,C,tag,paid,soft,lo,hi,arm)
        R.append((q,A))
    return dict(registered_origin=b.tolist(),registration=reg,paid_original_optional=int(soft.sum()),**d),R

def worker(job):
    n,i,P,W,reg=job
    r,C=evaluate(P,reg,W)
    return n,i,r,C

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("sides",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    D=z.out;D.mkdir(parents=True,exist_ok=True)
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES
    base=load_sides(z.sides)
    raw={}
    for n,r in groups(z.baseline):
        if n>max(DONORS):break
        if n in DONORS:raw[n]=r
    config=dict(scope='finite true-unit closed four-corner interleaving collar, no fitted poses',donors=DONORS,
       ordinary_and_gate_n=TARGET,registrations=REGISTER,criterion='exact all four parser routes; +2 genuine full squares vs BOTH controls at same width; cycle across all four corner/legs; and exact current score gain required for offer discussion',
       held_width='exact max donor v20 side + 1.00005',no_external_positions=True,
       candidate_guard=SG,optional_notch_depth=NOTCH,sector_capacity=NOM,
       presolver_disabled=True,solver_seconds_per_case=SEC,num_workers=2)
    (D/'preregister.json').write_text(json.dumps(config,indent=2)+'\n')
    P={};refs={};jobs=[]
    for n in DONORS:
        r=raw[n];rt=routes(n,r);assert all(t['side']for t in rt.values())
        p=np.asarray(r,float);L=max(float(t['side'])for t in rt.values());W=L+1.00005
        q,_=frame_rows(p,1);z0=bounds(q);H=max(z0[2]-z0[0],z0[3]-z0[1])
        v=exact(q,H,D,f'n{n}_ordinary');assert v['side']and v['side']<W and v['n']==TARGET[n][0]
        refs[n]=dict(source_routes=rt,ordinary=v,width=W)
        P[n]=p
        jobs.extend((n,i,p,W,g)for i,g in enumerate(REGISTER))
    result=dict(spec=config,reference=refs,cases=[])
    with ProcessPoolExecutor(max_workers=2)as pool:
        for n,i,r,C in pool.map(worker,jobs):
            A=[];w=refs[n]['width']
            for row,q in C:
                if q is not None:
                    b=bounds(q);L=max(b[2]-b[0],b[3]-b[1])
                    v=exact(q,L,D,f'n{n}_reg{i}_{row["arm"]}')
                    assert v['side'] and v['side']<=w
                    row['witness']=v
                    ref=base[v['n']]
                    row['exact_S13_gain']=None if ref is None else (float(ref)-v['side'])/math.sqrt(v['n'])
                A.append(row)
            ord_n=refs[n]['ordinary']['n']
            cases=dict(donor=n,registration=i,material=r,results=A)
            u,b=A;v=b.get('witness')
            cases['passes_true_plus2_gate']=bool(v and b['all_four_legs_validated'] and v['n']>=max(ord_n,u.get('actual_count',0))+2)
            result['cases'].append(cases)
            print(n,i,[(x['arm'],x.get('actual_count'),x.get('optimizer_upper'),x.get('finite_clique_upper'),x.get('all_four_legs_validated'))for x in A],flush=True)
    (D/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
