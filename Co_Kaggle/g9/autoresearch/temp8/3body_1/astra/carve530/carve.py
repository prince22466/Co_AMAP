"""One fixed n577 -> n530 reverse frame. Source shift bits are independent per ID."""
from pathlib import Path
import csv, io, json, hashlib, sys, time, warnings, math
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from refit import separating_axes
from cavity import half
from choose import align
from transfer_patch import serialize, verify, group
from transfer import length

SRC=577
N=530
INC=23.525338814630194
WALL=1e-8
GRID=(1e-8,.005,.01,.015,.020,.02499)
SH=np.array([[0,0],[1,0],[0,1],[1,1]])
def sha(bb): return hashlib.sha256(bb).hexdigest()
def get_donor(src):
    # Filter by the n field in bytes, BEFORE constructing any coordinate records.
    raw=group(src,SRC)
    rows=sorted(csv.DictReader(io.StringIO(raw.decode())),key=lambda r:int(r['square_id']))
    assert [int(r['square_id']) for r in rows]==list(range(SRC))
    p=np.asarray([[float(r[j]) for j in ('x','y','angle')] for r in rows])
    return align(p),sha(raw)

def shifted(p,z):
    a=p[z//4].copy()
    a[:,:2]-=SH[z%4]
    return a

def wall(q,W):
    h=half(q[:,2,None])
    return np.maximum(h-q[:,:2],h+q[:,:2]-W).max(1)

def pairs(q):
    i,j=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    u,h=separating_axes(q,i,j)
    p=h-np.sum(u*(q[i,:2]-q[j,:2]),axis=1)
    return i,j,p

def conflict_graph(p,z,W,eps):
    q=shifted(p,z)
    ok=wall(q,W)<=WALL
    z=z[ok]
    i,j,pen=pairs(q[ok])
    bad=(z[i]//4==z[j]//4)|(pen>eps)
    return z,i[bad],j[bad]

def check(p,z,W,eps):
    assert len(set(z//4))==len(z)
    q=shifted(p,z)
    w=wall(q,W)
    i,j,pen=pairs(q)
    assert w.max()<=WALL and pen.max()<=eps,(w.max(),pen.max(),eps)
    cnt=[]
    for k in range(2):
        a=p[z//4,k]; b=SH[z%4,k]
        cnt.append(int(np.count_nonzero(a[b==0,None]>a[b==1][None,:]+WALL)))
    return dict(count=len(z),wall=max(0.,float(w.max())),overlap=max(0.,float(pen.max())),
                pairs_over_1e_8=int((pen>1e-8).sum()),sq_overlap=float(np.sum(np.maximum(0,pen)**2)),
                phase_counts=np.bincount(z%4,minlength=4).tolist(),order_inversions_xy=cnt)

def straight(p,T,eps):
    # A cut c admits either the entire left projection before c, or the entire
    # shifted right projection after c. Split any permitted overlap equally.
    d=(eps-1e-10)*.5
    h=half(p[:,2])
    opts=[]
    for k in range(2):
        a=p[:,k]
        l,r=a+h,a-h-1
        c=np.unique(np.clip(np.r_[0,T,l-d,r+d],0,T))[:,None]
        lo=(c>=l-d-1e-13)&(l<=T+WALL)
        hi=(c<=r+d+1e-13)&(r>=-WALL)
        assert not np.any(lo&hi)
        masks=np.unique(np.where(lo,0,np.where(hi,1,-1)),axis=0)
        opts.append(masks)
    # BLAS for float64 dot products of 0/1 indicators; ≤577 terms so exact.
    x,y=opts
    counts=(x>=0).astype(float)@(y>=0).astype(float).T
    i,j=np.where(counts==counts.max())
    a=x[i[0]];b=y[j[0]];keep=(a>=0)&(b>=0)
    return np.flatnonzero(keep)*4+a[keep]+2*b[keep]

def konig(B):
    # Sides L,R; alternating reachability from unmatched L exposes a maximum
    # independent set via Koenig's theorem. Transpose for the opposite tie.
    mate=maximum_bipartite_matching(B,perm_type='column')
    rev=np.full(B.shape[1],-1,dtype=int)
    rev[mate[mate>=0]]=np.flatnonzero(mate>=0)
    le=(mate<0);ri=np.zeros(B.shape[1],bool)
    work=list(np.flatnonzero(le))
    while work:
        s=work.pop()
        for r in B.indices[B.indptr[s]:B.indptr[s+1]]:
            if ri[r]:continue
            ri[r]=True
            assert rev[r]>=0
            if not le[rev[r]]:
                le[rev[r]]=True
                work.append(rev[r])
    assert le.sum()+(~ri).sum()==sum(B.shape)-(mate>=0).sum()
    return np.flatnonzero(le),np.flatnonzero(~ri)

def one_axis(p,z,axis,W,eps):
    bit=1<<axis
    u,i,j=conflict_graph(p,np.r_[z,z+bit],W,eps)
    l=int((u&bit==0).sum())
    assert np.all((i<l)&(j>=l))
    B=csr_matrix((np.ones(len(i)),(i,j-l)),shape=(l,len(u)-l))
    a,b=konig(B)
    yield np.sort(u[np.r_[a,b+l]])
    b,a=konig(B.T.tocsr())
    yield np.sort(u[np.r_[a,b+l]])

def sequential(p,T,eps):
    for k in (0,1):
        W=np.array([T+1,T+1]);W[k]=T
        for z in one_axis(p,np.arange(len(p))*4,k,W,eps):
            yield from one_axis(p,z,1-k,T,eps)

def cliques(m,i,j):
    # All maximal cliques. At most four labels can occur, as two different
    # source IDs in the same phase still have their original separation.
    g=[set() for _ in range(m)]
    for a,b in zip(i.tolist(),j.tolist()):
        g[a].add(b);g[b].add(a)
    out=[]
    def visit(r,P,X):
        if not P:
            if not X:out.append(r)
            return
        pivot=max(P|X,key=lambda a:len(P&g[a]))
        for v in sorted(P-g[pivot]):
            visit(r+[v],P&g[v],X&g[v])
            P.remove(v);X.add(v)
    for v in range(m):
        visit([v],{x for x in g[v] if x>v},{x for x in g[v] if x<v})
    ind=np.array([v for r in out for v in r],dtype=int)
    ptr=np.cumsum([0]+[len(r) for r in out])
    A=csr_matrix((np.ones(len(ind)),ind,ptr),shape=(len(out),m))
    assert np.all(A.sum(0)>=1) and np.all(A.sum(1)<=4)
    return A

def joint(p,T,eps,base,o):
    z,i,j=conflict_graph(p,np.arange(4*len(p)),T,eps)
    assert np.all(z[i]%4!=z[j]%4)
    A=cliques(len(z),i,j)
    m,n=A.shape
    log=dict(placements=n,edges=len(i),cliques=m,clique_hist=np.bincount(A.getnnz(axis=1)).tolist())
    # Scale the nonnegative LP dual to integer units. Any uncovered fraction
    # costs one additional singleton weight per uncovered unit.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol=linprog(-np.ones(n),A_ub=A,b_ub=np.ones(m),method='highs',
                  options={'threads':1,'time_limit':6.,'presolve':True})
    best=base
    upper=n
    if sol.success:
        unit=1000000
        y=np.maximum(0,np.rint(-sol.ineqlin.marginals*unit).astype('int64'))
        rem=np.maximum(0,unit-A.astype('int64').T@y)
        total=int(y.sum()+rem.sum())
        upper=total//unit
        log.update(lp=-sol.fun,weighted_cover_millionths=total,integer_cover_upper=upper)
        np.savez_compressed(o/('cover_%s.npz'%eps),y=y)
        sel=np.flatnonzero(sol.x>.5000001)
        if len(sel)>len(best) and (A[:,sel].sum(1)<=1).all():best=np.sort(z[sel])
    assert upper>=len(best)
    if upper>len(best) and time.process_time()<157:
        # A tiny preference for fewer shifts never changes the integer count.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sol=milp(-np.ones(n)+(z%4)/(8*n),integrality=np.ones(n),bounds=Bounds(0,1),
                  constraints=LinearConstraint(A,-np.inf,1),
                  options={'threads':1,'time_limit':min(18,158-time.process_time()),'mip_rel_gap':0.})
        log.update(milp_status=sol.message)
        if sol.x is not None:
            sel=np.flatnonzero(sol.x>.5)
            assert (A[:,sel].sum(1)<=1).all()
            if len(sel)>len(best):best=np.sort(z[sel])
            if sol.success:log['milp_numerical_max']=len(sel)
    log['matches_cover']=upper==len(best)
    return best,log

def diagnostics(p,arms,o):
    out={}
    for name,z in arms.items():
        w=shifted(p,z)
        # Uniform center dilation outside the selection solve buys enough
        # clearance for text and both pandas routes. Never treat as 530 if short.
        w[:,:2]*=1+3e-8
        bb=serialize(w)
        v=verify(bb,len(w))
        assert all(r['reason']=='ok' for r in v.values()),v
        nm=name+'_raw.csv'
        (o/nm).write_bytes(bb)
        out[name]=dict(count=len(z),file=nm,sha256=sha(bb),v20=v)
    return out

def main(src,o):
    p,digest=get_donor(src)
    T=length(p)-1
    assert abs(T-23.518286352542)<1e-8
    meta=dict(source=SRC,donor_sha=digest,trial_side=T,incumbent=INC,target=N,steps=[])
    print('donor',meta)
    qualify={k:[] for k in ['straight','sequential','joint']}
    thresholds={k:math.inf for k in qualify}
    for eps in GRID:
        st=straight(p,T,eps)
        seq=list(sequential(p,T,eps))
        sq=max(seq,key=lambda z:(len(z),-check(p,z,T,eps)['sq_overlap']))
        jt,g=joint(p,T,eps,max([st,sq],key=len),o)
        arms={'straight':st,'sequential':sq,'joint':jt}
        if eps==GRID[0]:zero=arms
        row=dict(eps=eps,graph=g,seq_counts=[len(z) for z in seq])
        for name,z in arms.items():
            row[name]=check(p,z,T,eps)
            if len(z)>=N:
                thresholds[name]=min(thresholds[name],eps)
                if not any(np.array_equal(z[:N],v) for v in qualify[name]):qualify[name].append(z[:N])
        np.savez_compressed(o/('shifts_%s.npz'%eps),**arms)
        row['cpu']=time.process_time()
        meta['steps'].append(row)
        print(json.dumps(row),flush=True)
        (o/'result.json').write_text(json.dumps(meta,indent=2))
    t=thresholds
    b=min(t['straight'],t['sequential'])
    legal_adv=len(zero['joint'])>max(len(zero['sequential']),len(zero['straight']))
    gate=t['joint']<.025 and (legal_adv or t['joint']<=.75*b)
    meta['gate']=gate
    meta['zero']=diagnostics(p,zero,o)
    if gate and t['joint']>GRID[0]:
        from finish import finish
        meta['finish']=finish(p,qualify,o,T)
    meta['cpu']=time.process_time()
    (o/'result.json').write_text(json.dumps(meta,indent=2))
    print('gate',gate,'zero',[(k,v['count'],v['v20']['decimal']['side']) for k,v in meta['zero'].items()],'CPU',meta['cpu'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
