"""Both-axis plateau hitting sets and physical endpoint clearance. No optimizer."""
import argparse, csv, hashlib, io, itertools, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from ..ultra_318.strike import verts, hv, sat_pairs, V20

GUARD=2.e-8
ARC=(0.,.05,.10,.176)
DRIFT=(0.,.025,.10,.25,.40)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def pose(path):
    [(n,raw)]=list(groups(path));assert n==91
    q=np.asarray(raw,float)
    a=verts(q).reshape(-1,2)
    q[:,:2]-=.5*(a.max(0)+a.min(0))
    return q,raw

def centers(q,tau):
    t=np.abs((q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    t=np.minimum(np.pi/4,t+tau+GUARD)
    return np.maximum(0,(np.cos(t)-np.sin(t))*.5-GUARD)

def cs(q,tau,drift=0):
    """Certificate: exact combinatorial groups of ten with strict guard plane."""
    h=centers(q,tau)
    A=[]
    for a in range(2):
        ll=q[:,a]-h;uu=q[:,a]+h
        for L in sorted(set(ll)):
            ids=tuple(map(int,np.flatnonzero((ll<=L)&(uu>L+2*drift+GUARD))))
            if len(ids)<10:continue
            for J in itertools.combinations(ids,10):
                u=float(min(uu[list(J)]));l=float(max(ll[list(J)]))
                A.append((a,J,l,u))
    return sorted(set(A))

def minimum(C,n):
    if not C:return (0,[],[])
    d=[0]*n
    for i,(_,g,_,_) in enumerate(C):
        for j in g:d[j]|=1<<i
    z={q:i for i,q in enumerate(d) if q}
    z={q:i for q,i in z.items() if not any(t!=q and (q&t)==q for t in z)}
    D={0:()}
    for k,j in sorted(z.items(),key=lambda z:z[1]):
        for i,S in list(D.items()):
            flag=i|k
            T=S+(j,)
            if flag not in D or len(T)<len(D[flag]):D[flag]=T
    X=D[(1<<len(C))-1]
    # Maximum greedily pairwise-disjoint subfamily: exact by all subsets here.
    sep=0
    for b in sorted(C,key=lambda q:(-(q[3]-q[2]),q[0],q[1])):
        m=sum(1<<j for j in b[1])
        if not m&sep:sep|=m
    return (len(X),list(X),[i for i in range(len(C)) if not any(j in C[i][1] for j in X)])

def contacts(q):
    i,j=cKDTree(q[:,:2]).query_pairs(1.48,output_type='ndarray').T
    b=sat_pairs(q,q,i,j)
    return set(zip(i[b<.035].tolist(),j[b<.035].tolist()))

def physical_walls(q):
    a=verts(q).reshape(-1,2);return float(np.max(np.ptp(a,axis=0)))

def signed(q,C,tau,drift,limit=1.8):
    """Single-winner-per-lock covering, all others have NOT moved.
    Angle envelope is optimistic: all bearings may shrink their plateaus
    independently. Signed moves may collide or create new locks."""
    h=centers(q,tau);LL=q[:,:2]-h[:,None]+drift;UU=q[:,:2]+h[:,None]-drift
    need={}
    for k,(a,J,_,_) in enumerate(C):
        for i in J:
            t=[j for j in J if j!=i]
            need.setdefault((i,a,1),{})[k]=float(min(UU[t,a])-LL[i,a]+GUARD)
            need.setdefault((i,a,-1),{})[k]=float(UU[i,a]-max(LL[t,a])+GUARD)
    per={}
    for i in range(len(q)):
        X=[];Y=[]
        for a,K in enumerate([X,Y]):
            K.append((0,0.))
            for s in (-1,1):
                N=need.get((i,a,s),{})
                for t in sorted(set(N.values())):
                    if t<=0 or t>limit:continue
                    Z=sum(1<<k for k,d in N.items() if d<=t)
                    K.append((Z,s*t))
        if len(X)+len(Y)>2:
            per[i]=[(m|n,x,y) for m,x in X for n,y in Y if m|n]
    D={0:(0.,0.,0,())}
    for l,P in per.items():
        for m,(obj,peak,n,Q) in list(D.items()):
            for k,x,y in P:
                if m|k==m:continue
                v=math.hypot(x,y)
                z=(obj+v,max(peak,v),n+1,Q+((l,x,y,k),))
                if (m|k not in D) or z<D[m|k]:D[m|k]=z
    r=D.get((1<<len(C))-1)
    return (r,need)

def bounds_assign(q,C,tau):
    # Every old lock has some separating pair projected by movement. If
    # max_j |z_j|<=e, the guard erodes 2e. Radius is rigorous for independent
    # per-axis moves; disjoint lock weights require distinct movers.
    coal=[]
    for a,g,l,u in C:
        coal.append((a,g,(u-l)*.5))
    # Exact maximum-weight disjoint group lower bound on sum of center
    # infinity norms. Move may contribute to >1 lock if labels intersect.
    winner=(0,0,[])
    for K in range(len(coal)+1):
        for ii in itertools.combinations(range(len(coal)),K):
            ids=set()
            for j in ii:
                if ids.intersection(coal[j][1]):break
                ids.update(coal[j][1])
            else:
                z=(sum(coal[j][2] for j in ii),K,list(ii))
                if z>winner:winner=z
    return list(winner)

def clearance(q,who,trial):
    base=q[who]
    Q=np.asarray(trial).reshape(-1,3)
    d=Q[:,None,:2]-base[None,:,:2]
    dl=(d*d).sum(axis=2)
    theta=Q[:,None,2];phi=base[None,:,2];b=theta-phi
    h=.5*(1+np.abs(np.cos(b))+np.abs(np.sin(b)))
    def uv(t):
        c=np.cos(t);s=np.sin(t)
        return np.maximum(abs(c*d[:,:,0]+s*d[:,:,1]),abs(-s*d[:,:,0]+c*d[:,:,1]))
    gap=np.maximum(uv(theta),uv(phi))-h
    return gap.min(axis=1),gap

def slot_tests(q,actions,C,tau):
    S=[p[0] for p in actions]
    held=[i for i in range(len(q)) if i not in S]
    Q=q.copy()
    for i,x,y,_ in actions:Q[i,:2]+=(x,y)
    L=physical_walls(q)+2e-6
    report=[]
    for i,x,y,m in actions:
        seen=[b for b in C if i in b[1]]
        opt=q[i,2]
        order=[q[i,2],q[i,2]+.10,q[i,2]-.10,0.,.25,-.25,np.pi/4]
        grid=np.arange(-25,26)*.04
        vx,vy=np.meshgrid(grid,grid)
        axy=np.c_[vx.flatten(),vy.flatten()]
        oo=np.repeat(axy,len(order),axis=0)
        t=np.tile(order,len(axy))
        pos=np.c_[q[i,:2]+oo,t]
        wall=np.max(abs(pos[:,:2]),axis=1)+hv(pos)<=L/2
        within=np.linalg.norm(oo,axis=1)<=1.00001
        # Original lock must actually be cut at this placement with other
        # lock labels still at their original coordinates and granted the
        # conservative max-bearing flattening. Sources are not changed.
        core=centers(q,tau)
        actual=centers(pos,0)
        cuts=np.ones(len(pos),bool)
        for k,b in enumerate(C):
            if (m>>k)&1==0:continue
            a,g,l,u=b;J=[j for j in g if j!=i]
            lo=max(q[J,a]-core[J]);hi=min(q[J,a]+core[J])
            cuts&=((pos[:,a]+actual<=lo-GUARD)|(pos[:,a]-actual>=hi+GUARD))
        val=np.flatnonzero(wall&within&cuts)
        if len(val):
            subset=pos[val];other=held
            e,GG=clearance(q,other,subset)
            k=int(np.argmax(e));j=val[k]
            B=sorted(zip(e[k]*0+GG[k],other))[:4]
            best=dict(gap=float(e[k]),displacement=oo[j].tolist(),angle=float(pos[j,2]),
                      blockers=[[int(z),float(gap)] for gap,z in B if gap<.04])
            fits=int(np.sum(e>=GUARD))
        else:
            best=None;fits=0
        v,gg=clearance(q,held,Q[i:i+1]);v=float(v[0]);gg=gg[0]
        W=sorted(zip(gg,held))[:4]
        report.append(dict(label=i,nominal=[x,y],straight_gate_gap=v,
            nominal_blockers=[[int(z),float(g)] for g,z in W if g<.04],
            masks_responsible=m,considered=len(val),individual_open_slots=fits,representative=best))
    Z=cs(Q,0.);Zq=cs(Q,tau)
    still=set((a,g) for a,g,_,_ in Zq)
    return dict(at_archived_width=L,slots=report,
                exact_old_cores_left_in_optimistic_gate=sum((a,g) in still for a,g,_,_ in C),
                physical_unchanged_bearing_nominal_new_current_lock_count=len(Z),
                warning='individual slots only; no compatible simultaneous layout or target-width certification')

def run_all(A):
    raw=json.loads((A/'lock_run'/'receipt.json').read_text())['geometry_inventory']
    R=[]
    for item in raw:
        path=A/item['path']
        assert sha(path)==item['four_route_sha256']
        q,x=pose(path)
        C=cs(q,.10,0.)
        H={f'{a:.3f}':{f'{d:.3f}':minimum(cs(q,a,d),len(q))[0] for d in DRIFT} for a in ARC}
        z,_=signed(q,C,.10,0.)
        g0=cs(q,0.,0.)
        u= None # potentially exponential; recompute on selected seeds only
        V=dict(path=item['path'],L=float(item['side']),sha=item['four_route_sha256'],
              core_counts=[sum(r[0]==a for r in C) for a in range(2)],hitting=H,
              nominal_hitting=minimum(g0,len(q))[0],bound=bounds_assign(q,C,.10),
              optimistic_actions=z,unchanged_actions=u, groups=C)
        print(V['path'],V['L'],V['core_counts'],H['0.100'],tuple(z[:3]) if z else None,flush=True)
        R.append(V)
    return R

def routes(path):
    _,r=pose(path)
    W={'decimal':r,'python':[[repr(float(x)) for x in t] for t in r]}
    for mode in (None,'round_trip'):
        rpt=pd.read_csv(path,float_precision=mode).to_csv(index=False);D=pd.read_csv(io.StringIO(rpt),dtype=str)
        W['pandas_'+str(mode)]=list(map(tuple,D[['x','y','angle']].to_numpy()))
    return dict((k,verify((91,v))) for k,v in W.items())

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();assert sha(Path('autoresearch/common/official_v20.ipynb'))==V20
    D=p.out;D.mkdir(exist_ok=True,parents=True)
    r=run_all(p.archive)
    (D/'inventory.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
