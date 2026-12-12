"""Equal-budget walks over full-count, legal, fixed-bearing branch minima."""
import csv, io, json, math, sys, hashlib, warnings
from pathlib import Path
from decimal import Decimal as DD
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from choose import align
from cavity import half
from transfer import read, length
from transfer_patch import serialize,verify,group
from refit import separating_axes
warnings.filterwarnings('ignore',category=OptimizeWarning)
PAD=1e-8
TOL=1e-6
def dock(p,m):
    i,j,k,turn,side=m
    q=p.copy();phi=q[j,2]+k*np.pi/2
    if turn!=999:q[i,2]=q[j,2]+math.radians(turn)
    r=.5+half(q[i,2]-q[j,2])
    u=np.array([np.cos(phi),np.sin(phi)]);v=np.array([-u[1],u[0]])
    q[i,:2]=q[j,:2]+(r+PAD)*u+side*v
    return q
def opt(p):
    n=len(p);i,j=np.triu_indices(n,1);u,h=separating_axes(p,i,j);k=len(i);K=2*n
    edges=np.c_[2*i,2*i+1,2*j,2*j+1].ravel()
    wall=np.c_[np.arange(K),np.full(K,K)].ravel()
    rr=np.r_[np.arange(k).repeat(4),np.arange(k,k+K).repeat(2)]
    cc=np.r_[edges,wall];vv=np.r_[np.c_[-u,u].ravel(),np.tile([1,-1],K)]
    A=coo_matrix((vv,(rr,cc)),shape=(k+K,K+1)).tocsc()
    box=np.repeat(half(p[:,2]),2);L=length(p)+3
    r=linprog(np.r_[np.zeros(K),1.],A_ub=A,b_ub=np.r_[-h-PAD,-box-PAD],bounds=[(t+PAD,None) for t in box]+[(0,L)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    return None if not r.success else np.c_[r.x[:-1].reshape(-1,2),p[:,2]]
def proposal(p,m):
    q=dock(p,m)
    for k in range(2):
        v=opt(q)
        if v is None:
            # Matching compute allowance even when a branch LP fails: the
            # second solve is a recertification and never produces a move.
            if k==0:opt(p)
            return None
        q=v
    return q
def edge(p):
    n=len(p);i,j=np.triu_indices(n,1);u,h=separating_axes(p,i,j)
    g=((p[i,:2]-p[j,:2])*u).sum(1)-h
    # WL colors from ACTUAL near-contact pairs only, no SAT labels or tile IDs.
    active=g<1e-5;f=[[] for _ in range(n)]
    for x,y in zip(i[active],j[active]):f[x].append(y);f[y].append(x)
    col=['a']*n
    for _ in range(3):
        col=[hashlib.sha256((col[x]+'|'+','.join(sorted(col[y] for y in z))).encode()).hexdigest()[:12] for x,z in enumerate(f)]
    fp=hashlib.sha256(('|'.join(sorted(col))).encode()).hexdigest()[:20]
    return g,fp
def changed(a,b):
    return int(np.sum((a<1e-5)&(b>.025))),int(np.sum((b<1e-5)&(a>.025)))
def v20(q):
    # 17 significant digits round-trip every finite binary64 coordinate.
    # This keeps exact face ties from flickering on a coarse textual rewrite.
    n=len(q);st=io.StringIO();w=csv.writer(st,lineterminator='\n');w.writerow(['id','n','square_id','x','y','angle'])
    w.writerows([[n*(n-1)//2+j,n,j,*[format(float(x),'.17g') for x in z]] for j,z in enumerate(q)])
    bb=st.getvalue().encode();v=verify(bb,n)
    return max(DD(z['side']) for z in v.values()) if all(z['reason']=='ok' for z in v.values()) else None,bb,v

def parse_nodes(byte):
    return np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(io.StringIO(byte.decode()))])
def walk(p,tape,uphill,source=None,archive=None):
    if source is None:base,bb,ck=v20(p)
    else:
        bb=source;ck=verify(bb,len(p))
        base=max(DD(z['side']) for z in ck.values()) if all(z['reason']=='ok' for z in ck.values()) else None
    assert base is not None
    d,fp=edge(p);L=base;best=(base,bb,ck);seen={fp};trace=[];accepted=[]
    for step,m in enumerate(tape):
        q=proposal(p,m);r=dict(step=step,proposal=m,prior=float(L),lp_calls=2,accepted=False)
        if q is None:r['status']='infeasible_lp';trace.append(r);continue
        val,byte,v=v20(q)
        if val is None:r['status']='metric_rejected';trace.append(r);continue
        # Re-read the same bytes whose three routes passed, before this state
        # can become the parent of another proposed local minimum.
        q=parse_nodes(byte)
        digest=hashlib.sha256(byte).hexdigest()
        if archive is not None: archive[digest]=byte.decode()
        dg,f=edge(q);lost,new=changed(d,dg);diverse=f not in seen and min(lost,new)>0
        # Both admit downhill and equal-side branches. Uphill requires a
        # never-visited unlabeled contact fingerprint and robust pair changes.
        better=val<L-DD('0.000001');same=abs(val-L)<=DD('0.000001')
        ok=better or (same and diverse) or (uphill and diverse and val<=base+DD('1.25'))
        r.update(status='legal',side=str(val),sha256=digest,three_route_sides={k:x['side'] for k,x in v.items()},fp=f,lost=lost,new=new,unseen=f not in seen,diverse=diverse,accepted=ok)
        if val<best[0]:best=(val,byte,v)
        if ok:
            p=q;d=dg;fp=f;seen.add(f);L=val;accepted.append(step)
        trace.append(r)
    return dict(base=str(base),best=str(best[0]),end=str(L),accepted=accepted,visited=len(seen),trace=trace),best
