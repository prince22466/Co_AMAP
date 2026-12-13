"""Finite S13 donor comparison; no outside coordinates."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from ..ultra_318.strike import verts, V20
SRC=next(p for p in (Path("submissions/submission_13.csv"),Path("submission_13.csv")) if p.is_file())
assert hashlib.sha256(SRC.read_bytes()).hexdigest()=="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
assert hashlib.sha256(Path("autoresearch/common/official_v20.ipynb").read_bytes()).hexdigest()==V20
want=set(range(174,184))
P={n:[] for n in want}
for r in csv.DictReader(SRC.open()):
    n=int(r["n"])
    if n in want: P[n].append([float(r[k]) for k in ("x","y","angle")])
for n, rows in P.items():
    p=P[n]=np.array(rows)
    assert len(p)==n
    v=verts(p).reshape(-1,2)
    p[:,:2]+=7-(v.min(0)+v.max(0))/2
    p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
Q=P[183]
def orient(p,j,k):
    p=p.copy()
    if j:
        p[:,0]=14-p[:,0]
        p[:,2]=-p[:,2]
    for _ in range(k):
        x,y=p[:,:2].T.copy()
        p[:,0]=14-y
        p[:,1]=x
    return p
def distances(p):
    d=np.max(abs(Q[:,None,:2]-p[None,:,:2]),axis=2)
    a=abs((Q[:,None,2]-p[None,:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    return d,a
out=[]
for n in sorted(want-{183}):
    menu=[]
    for j in range(2):
      for k in range(4):
        p=orient(P[n],j,k)
        d,a=distances(p)
        key=[]
        for tol in (0.005,.025,.1,.25):
            ok=(d<=tol)&(a<=tol)
            ri,ci=linear_sum_assignment(~ok)
            key.append(int(ok[ri,ci].sum()))
        menu.append((key,j,k,p))
    key,j,k,p=max(menu,key=lambda r:r[0])
    out.append(dict(n=n, matched=key, reflection=j, quarter_turns=k, moved_at_0_25=n-key[-1], matching_mode="same threshold in xy-Linf and radians"))


# Graph objective is exact for each finite conflict matrix. Arithmetic used to
# build the matrix is floating point; any candidate must pass the hard readers.
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from ..ultra_58_phasehub.core import audit_control
GATE=13.9999
OUT=Path(__file__).parent
pad=lambda p: np.c_[(p[:,:2]-7)*1.0000002,p[:,2]]
def credits(h,p,cutoff):
    d=p[None,:,:2]-h[:,None,:2]
    h_cos=np.cos(h[:,2])[:,None]
    h_sin=np.sin(h[:,2])[:,None]
    p_cos=np.cos(p[:,2])[None,:]
    p_sin=np.sin(p[:,2])[None,:]
    z=h[:,None,2]-p[None,:,2]
    need=(1+np.abs(np.cos(z))+np.abs(np.sin(z)))/2
    dx,dy=d[:,:,0],d[:,:,1]
    gap=np.maximum.reduce([abs(dx*h_cos+dy*h_sin),abs(-dx*h_sin+dy*h_cos),
                           abs(dx*p_cos+dy*p_sin),abs(-dx*p_sin+dy*p_cos)])-need
    return gap < cutoff
def best_hybrid(H,p,edges,forced=()):
    left=~edges[:,forced].any(1) if len(forced) else np.ones(len(H),bool)
    right=np.ones(len(p),bool); right[list(forced)]=False
    e=edges[np.ix_(left,right)]
    # Konig: reachable alternating vertices from unmatched left seats.
    match=maximum_bipartite_matching(csr_matrix(e),perm_type="column")
    ml=match[match>=0]
    seen=match<0
    reach=np.zeros(e.shape[1],bool)
    while True:
        new=e[seen].any(0)
        if np.array_equal(new,reach):break
        reach=new
        seen[match>=0]=reach[ml]
    assert not np.any(e[np.ix_(seen,~reach)])
    a=np.flatnonzero(left)[seen]
    b=np.r_[np.flatnonzero(right)[~reach],np.asarray(forced,dtype=int)]
    assert len(a)+len(b)==e.shape[0]+e.shape[1]-len(ml)+len(forced)
    assert not np.any(edges[np.ix_(a,b)])
    return a,b

H=pad(Q)
def distinct(p):
    dp=np.max(abs(H[:,None,:2]-p[None,:,:2]),axis=2)
    da=abs((H[:,None,2]-p[None,:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    return ~((dp<=.005)&(da<=.005)).any(0)
best=[];wins=[];relaxed=[]
for nn in sorted(want-{183}):
    top=(-1,-1);toprow=None;nA=0;truth=None
    for j in range(2):
      for k in range(4):
        p0=pad(orient(P[nn],j,k))
        v=verts(p0).reshape(-1,2)
        for tx in np.linspace(-GATE/2-v.min(0)[0]+1e-8,GATE/2-v.max(0)[0]-1e-8,5):
          for ty in np.linspace(-GATE/2-v.min(0)[1]+1e-8,GATE/2-v.max(0)[1]-1e-8,5):
            nA+=1
            p=p0.copy()
            p[:,:2]+=(tx,ty)
            e=credits(H,p,3e-8)
            er=credits(H,p,-3e-8)
            ar,br=best_hybrid(H,p,er)
            if len(ar)+len(br)>183:relaxed.append((nn,j,k,tx,ty,len(ar)+len(br)))
            a,b=best_hybrid(H,p,e)
            if len(a)+len(b)>183:wins.append((nn,j,k,tx,ty,len(a)+len(b)))
            # Full single-seat force covers presence of any genuinely moved tile.
            d=distinct(p)
            unforced=len(a)+len(b)
            if unforced<=top[0]:continue
            checks=[(a,b)] if np.any(d[b]) else (best_hybrid(H,p,e,[i]) for i in np.flatnonzero(d))
            for a,b in checks:
                key=(len(a)+len(b),int(d[b].sum()))
                if key[0]>top[0]:
                    top=key
                    toprow=dict(n=nn,phases=200,reflection=j,turn=k,shift=[float(tx),float(ty)],held_H=a.tolist(),donor_b=b.tolist(),changed_count=key[1],total=key[0],counterexample_to_183=key[0]>183)
                    truth=np.r_[H[a],p[b]]
                if key[0]==unforced:break
    assert nA==200
    best.append(toprow)
    if truth is not None:
        truth[:,:2]+=GATE/2
        toprow["audit"]=audit_control(OUT/"best"/str(nn),truth,GATE)
summary=dict(pose_match=out,arrangements=200*len(best),any_count_over_183=wins,relaxed_count_over_183=relaxed,best_with_at_least_one_distinct_donor=best)

# Among all layouts of best count, maximize fresh surrounding-body poses
# before total fresh poses. Use integer weights on a minimum vertex cut.
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from scipy.sparse import coo_matrix
LIVE=[7,8,9,10,11,111,112,113,114,118,141]

WGT=100000
def unmatched(p,refs,tol):
    dp=np.max(abs(refs[:,None,:2]-p[None,:,:2]),axis=2)
    da=abs((refs[:,None,2]-p[None,:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    return ~((dp<=tol)&(da<=tol)).any(0)
def weighted(p,e,body,new):
    a0,b0=np.where(e)
    a,b=len(H),len(p)
    sink=a+b+1
    rightw=WGT+body.astype(int)*200+new.astype(int)
    # This capacity is larger than the total removable finite weight.
    huge=a*WGT+int(rightw.sum())+1
    RR=np.r_[np.zeros(a,int),1+a+np.arange(b),1+a0]
    CC=np.r_[1+np.arange(a),np.full(b,sink),1+a+b0]
    VV=np.r_[np.full(a,WGT),rightw,np.full(len(a0),huge)]
    net=coo_matrix((VV,(RR,CC)),shape=(sink+1,sink+1)).tocsr()
    f=maximum_flow(net,0,sink)
    res=net-f.flow
    res.eliminate_zeros()
    see=np.zeros(sink+1,bool)
    see[breadth_first_order(res,0,return_predecessors=False)]=True
    assert not see[sink]
    aa=np.flatnonzero(see[1:1+a])
    bb=np.flatnonzero(~see[1+a:sink])
    assert not e[np.ix_(aa,bb)].any()
    assert f.flow_value==(a-len(aa))*WGT+rightw[see[1+a:sink]].sum()
    return aa,bb

weighted_runs=[]
for n in (180,181,182):
    top=(-1,-1,-1);toprow=None
    for j in range(2):
      for k in range(4):
        p0=pad(orient(P[n],j,k))
        v=verts(p0).reshape(-1,2)
        for tx in np.linspace(-GATE/2-v.min(0)[0]+1e-8,GATE/2-v.max(0)[0]-1e-8,5):
          for ty in np.linspace(-GATE/2-v.min(0)[1]+1e-8,GATE/2-v.max(0)[1]-1e-8,5):
            p=p0.copy()
            p[:,:2]+=(tx,ty)
            fresh=unmatched(p,H,.025)
            # New tiles close to the interaction with the guarded core,
            # AND outside the previously freed window roles' footprints.
            body=fresh & unmatched(p,H[LIVE],.67) & (p[:,0]<-1.7) & (p[:,1]<-.1)
            e=credits(H,p,3e-8)
            a,b=weighted(p,e,body,fresh)
            key=(len(a)+len(b),int(body[b].sum()),int(fresh[b].sum()))
            if key>top:
                top=key
                x=np.r_[H[a],p[b]]
                x[:,:2]+=GATE/2
                top_row=dict(n=n,key=key,host=a.tolist(),donor=b.tolist(),
                    local_body_centers=x[len(a):][body[b]].tolist(),
                    symmetry=(j,k),shift=(float(tx),float(ty)))
    top_row["audit"]=audit_control(OUT/"weighted"/str(n),x,GATE)
    weighted_runs.append(top_row)
summary["weighted_runs"]=weighted_runs
summary["sha256"]={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()
    for sub in ("best","weighted") for p in sorted((OUT/sub).glob("*/*.csv"))}
print(json.dumps(summary,indent=2))
