"""Connected seam exchanges for n72 near the n70/71 donors. Every freed pose can change at once."""
import argparse, csv, io, itertools, json, math, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.stats import qmc
from autoresearch.common.geometry import groups, bounds, side, save_candidates
from autoresearch.common.score_official import verify
from ..vacancy_relax import optimize,repair_fixed_axis,repair_uniform,check

def h(a):
    return .5*(abs(np.cos(a))+abs(np.sin(a)))
def gap(P,Q):
    d=P[:,None,:2]-Q[None,:,:2];a,b=P[:,None,2],Q[None,:,2];x,y=d[...,0],d[...,1]
    return np.maximum.reduce((abs(x*np.cos(a)+y*np.sin(a)),abs(-x*np.sin(a)+y*np.cos(a)),abs(x*np.cos(b)+y*np.sin(b)),abs(-x*np.sin(b)+y*np.cos(b))))-.5-h(a-b)
def gap_pairs(P,Q):
    d=P[:,:2]-Q[:,:2];a,b=P[:,2],Q[:,2];x,y=d[:,0],d[:,1]
    return np.maximum.reduce((abs(x*np.cos(a)+y*np.sin(a)),abs(-x*np.sin(a)+y*np.cos(a)),abs(x*np.cos(b)+y*np.sin(b)),abs(-x*np.sin(b)+y*np.cos(b))))-.5-h(a-b)
def project(p,L):
    lo,bo,hi,to=bounds(p)
    p=p.copy();p[:,:2]+=np.array([(L-lo-hi)/2,(L-bo-to)/2])
    return p
def quarter(theta):
    return np.column_stack((np.cos(theta),np.sin(theta)))
def obstacle_edges(outer,a,L):
    # Convex Minkowski sums: every row is one allowed-face separating line.
    b=outer[:,2]; n=np.stack((quarter(b),quarter(b+np.pi/2),np.tile(quarter(np.array([a,a+np.pi/2])),(len(b),1,1))[:,0],np.tile(quarter(np.array([a,a+np.pi/2])),(len(b),1,1))[:,1]),axis=1)
    n=np.concatenate((n,-n),axis=1)
    supports=.5+h(b-a)
    w=(n*outer[:,None,:2]).sum(axis=2)+supports[:,None]
    n=n.reshape(-1,2);w=w.ravel()
    walls=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    n=np.vstack((n,walls));w=np.r_[w,[L-h(a),-h(a),L-h(a),-h(a)]]
    return n,w
def xs(n,b,lo,hi):
    i,j=np.triu_indices(len(n),1)
    d=n[i,0]*n[j,1]-n[i,1]*n[j,0]
    m=abs(d)>1e-8;i,j,d=i[m],j[m],d[m]
    x=(b[i]*n[j,1]-n[i,1]*b[j])/d
    y=(n[i,0]*b[j]-b[i]*n[j,0])/d
    p=np.c_[x,y];return p[np.all((p>=lo-1e-9)&(p<=hi+1e-9),axis=1)]
def grid_region(lo,hi,delta=.23):
    col=np.arange(lo[0],hi[0]+1e-12,delta);row=np.arange(lo[1],hi[1]+1e-12,delta)
    return np.array(np.meshgrid(col,row)).reshape(2,-1).T
def make_pool(fixed,patch,focus,L,tau,seed):
    near=fixed[np.min(np.linalg.norm(fixed[:,None,:2]-patch[None,:,:2],axis=2),axis=1)<2.05] if len(fixed) else fixed
    lo=np.maximum([.5,.5],np.min(patch[:,:2],axis=0)-.86);hi=np.minimum([L-.5,L-.5],np.max(patch[:,:2],axis=0)+.86)
    nearby=np.r_[near,patch]
    folded=(nearby[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    angles=list(sorted(set(np.round(np.r_[0.,-.12,.12,-np.pi/4,np.radians([-36,-30,-24,-18,18,24,30,36]),folded[abs(folded)>.002]],6))))
    if len(angles)>27:
        angles=sorted(angles,key=lambda x:(x not in (0.,-.785398,-.12,.12),abs(x-np.median(folded))))[:27]
    grid=grid_region(lo,hi)
    # Birth bank is generated afresh; the deleted patch contributes contact normals, not only old poses.
    ps=[patch]
    protected=[patch]
    for a in angles:
        lo1=np.maximum(lo,h(a));hi1=np.minimum(hi,L-h(a))
        if min(hi1-lo1)<0:continue
        n,b=obstacle_edges(nearby,a,L)
        g=np.r_[xs(n,b,lo1,hi1),grid[np.all((grid>=lo1)&(grid<=hi1),axis=1)]]
        cand=np.c_[g,np.full(len(g),a)]
        if not len(cand):continue
        hard=np.maximum(0.,-gap(cand,near)) if len(near) else np.zeros((len(cand),1))
        m=hard.max(axis=1)<=tau+4e-7
        cand=cand[m];hard=hard[m]
        if len(cand):
            patchgap=gap(cand,patch).min(axis=1)
            valid=np.flatnonzero(patchgap>=-4e-7)
            if len(valid):
                protected.append(cand[valid[np.argsort(-patchgap[valid])[:5]]])
            # Keep several sites per coarse spatial cell, preferring low exterior overlap.
            key=np.rint(cand[:,:2]/.17).astype(int);best={}
            score=np.sum(hard**2,axis=1)+1e-4*np.maximum(-patchgap,0)**2
            score+=1e-5*np.linalg.norm(cand[:,:2]-focus[None,:],axis=1)
            for i,k in enumerate(map(tuple,key)):
                if k not in best or score[i]<score[best[k]]:best[k]=i
            ps.append(cand[list(best.values())])
    # Whole patch branch changes: oriented components may exchange bearing, or move coherently.
    n=len(patch)
    draws=qmc.Sobol(d=4,scramble=True,seed=seed).random_base2(5)
    for u in draws:
        a=(u[2]-.5)*.8;c,s=np.cos(a),np.sin(a)
        R=np.array([[c,s],[-s,c]])
        center=patch[:,:2].mean(axis=0)
        v=(patch[:,:2]-center)@R*(.93+.14*u[3])+center+(u[:2]-.5)*.70
        ps.append(np.c_[v,patch[:,2]+a])
    safeguarded=np.unique(np.round(np.vstack(protected),9),axis=0)
    p=np.unique(np.round(np.vstack([*ps,safeguarded]),9),axis=0)
    p=p[np.max(np.abs(p[:,:2]-L/2),axis=1)+h(p[:,2])<=L/2+2e-8]
    d=np.maximum(0.,-gap(p,fixed)) if len(fixed) else np.zeros((len(p),1))
    v=d.max(axis=1)
    p,d=p[v<=tau+4e-7],d[v<=tau+4e-7]
    loss=np.sum(d*d,axis=1)
    if len(p)>460:
        z=np.floor(p[:,:2]/.19).astype(int)
        idx=np.argsort(loss+5e-6*np.linalg.norm(p[:,:2]-focus[None,:],axis=1))
        keep={}
        tiers=[[],[],[]]
        for j in idx:
            key=tuple(z[j])
            v=keep.setdefault(key,0)
            if v<3:
                tiers[v].append(j)
                keep[key]+=1
        selected=np.hstack(tiers).astype(int)[:600]
        # Do not silently drop old sites or let duplicate bearings displace a whole region.
        orig=np.linalg.norm(p[:,None,:]-safeguarded[None,:,:],axis=2).min(axis=1)<4e-9
        mask=orig.copy();mask[selected]=True
        p,loss=p[mask],loss[mask]
    return p,loss

def choose(p,loss,tau,k,seconds):
    if len(p)==0:return None,{"pool":0}
    i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T
    bad=gap_pairs(p[i],p[j]) < -tau-2e-7
    i,j=i[bad],j[bad]
    # Position cliques: no two selected poses can be closer than (1-tau)/sqrt(2) in
    # Euclidean distance. A cell of side 0.45 is strictly below that diameter here.
    loc=np.floor(p[:,:2]/.45).astype(int)
    bins={}
    for idx,ij in enumerate(map(tuple,loc)):bins.setdefault(ij,[]).append(idx)
    cliques=[v for v in bins.values() if len(v)>1]
    row=np.arange(len(i))
    RR=[row,row];CC=[i,j]
    for c,ids in enumerate(cliques,len(i)):
        RR.append(np.full(len(ids),c));CC.append(np.array(ids))
    H=coo_matrix((np.ones(sum(map(len,CC))),(np.hstack(RR),np.hstack(CC))),shape=(len(i)+len(cliques),len(p))).tocsc()
    out=milp(-np.ones(len(p))+loss*.005,integrality=np.ones(len(p)),bounds=Bounds(0.,1.),constraints=LinearConstraint(H,-np.inf,1.),options=dict(mip_rel_gap=0.,time_limit=seconds))
    rec=dict(pool=len(p),edges=len(i),status=int(out.status),upper=None)
    if getattr(out,'mip_dual_bound',None) is not None: rec['upper']=float(-out.mip_dual_bound)+.005*float(sum(loss))
    if out.x is None:return None,rec
    ids=np.flatnonzero(out.x>.5)
    rec['count']=len(ids)
    if len(ids)>k:ids=ids[np.argsort(loss[ids])[:k]]
    return p[ids],rec

def release(p,L):
    q=p.copy()
    result=[]
    for j in (0,.018,.036,.015,0):
        q,st,(e,v)=optimize(q,L+j,250)
        result.append([e,v,st])
    lp,l=repair_fixed_axis(q)
    if l is None:
        lp,l=repair_uniform(q)
    rows,verified=check(lp)
    return rows,verified,result

def gate(path,n,rows):
    save_candidates(path,{n:rows})
    raw=dict(groups(path))[n]
    pandas=pd.read_csv(io.StringIO(pd.read_csv(path).to_csv(index=False)),dtype=str)
    rr=list(map(tuple,pandas[['x','y','angle']].to_numpy()))
    rr2=[[str(float(v)) for v in x] for x in raw]
    return dict(sha=hashlib.sha256(path.read_bytes()).hexdigest(),raw=verify((n,raw)),python=verify((n,rr2)),pandas=verify((n,rr)))
def select(p,L,i,k,mode):
    d=np.linalg.norm(p[:,None,:2]-p[None,:,:2],axis=2)
    eligible=np.max(np.abs(p[:,:2]-L/2),axis=1) > L/2-2.
    a=abs(np.sin(p[:,2]*2))>.08
    mix=(np.sum((a[:,None]!=a[None,:])&(d<1.6),axis=1))
    if mode=='splice':
        vals=np.flatnonzero((mix>=1)&eligible)
        if not len(vals):vals=np.flatnonzero(mix>=1)
        if not len(vals):vals=np.arange(len(p))
    elif mode=='boundary':
        vals=np.flatnonzero(eligible)
        if not len(vals):vals=np.arange(len(p))
    else: vals=np.arange(len(p))
    pivot=vals[i%len(vals)]
    seen={pivot}
    # Grow a connected patch. Prioritize crossing bearing boundary rather than a geometrical circle.
    for s in range(k-1):
        ids=np.fromiter(sorted(seen),dtype=int);ext=np.array([v for v in range(len(p)) if v not in seen])
        dd=d[ext[:,None],ids]
        cost=dd.min(axis=1)+.09*d[pivot,ext]
        if mode=='splice': cost-=.23*np.minimum(mix[ext],1)
        seen.add(ext[np.argmin(cost)])
    ix=np.fromiter(sorted(seen),dtype=int)
    return p[[i for i in range(len(p)) if i not in seen]],p[ix],p[pivot,:2]
def control(out):
    L=2+1/math.sqrt(2)+4e-6
    f=np.array([[.5,.5,0],[.5,L-.5,0],[L-.5,.5,0]])
    patch=np.array([[L-.5,L-.5,0.]])
    p,loss=make_pool(f,patch,patch[0,:2],L,0.,676)
    q,r=choose(p,loss,0.,2,1.5)
    rows,sc=check(repair_uniform(np.r_[f,q])[0])
    assert len(rows)==5 and sc<L+4e-7,(r,sc)
    ctl=gate(out/'control.csv',5,rows)
    W=L+2
    frame=np.array([(i+.5,j+.5,0) for i in range(2) for j in range(4)]+[(i+.5,j+.5,0) for i in range(2,4) for j in range(2)])
    corners=np.array([(x+2,y+2,0.) for x in [.5,L-.5] for y in [.5,L-.5]])
    patch=np.r_[corners,frame[[9,11]]];fixed=np.delete(frame,[9,11],axis=0)
    pool,loss=make_pool(fixed,patch,np.array([3.3,3.8]),W,0.,42195)
    result,m=choose(pool,loss,0.,7,4.)
    all_rows,span=check(repair_uniform(np.r_[fixed,result])[0])
    assert len(all_rows)==17 and span<W+4e-7,(m,span)
    return dict(single=ctl,connected_plus_one=gate(out/'connected_control.csv',17,all_rows),connected_pool=m)
def run(args):
    O=Path(args.out)
    O.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(Path(args.input).read_bytes()).hexdigest()
    if digest!='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616':
        raise ValueError(f'Unrecognized Submission 13 SHA: {digest}')
    layout={n:np.array(r,float) for n,r in groups(Path(args.input)) if 68<=n<=71}
    report=dict(control=control(O),input_sha256=digest,records=[],target=72,L=args.side)
    L=args.side
    refinements=[]
    for d in [71,70,69,68]:
        p=project(layout[d],L)
        for t in range(args.trials):
            for k in (5,8,11):
                mode=('splice','boundary','all')[t%3];i=t//3
                fixed,patch,z=select(p,L,i,k,mode)
                for tau in (0.,.04,.09):
                    key=dict(donor=d,trial=t,cut=k,mode=mode,allowed_overlap=tau)
                    pp,loss=make_pool(fixed,patch,z,L,tau,d*937+t*17+k)
                    q,rec=choose(pp,loss,tau,72-len(fixed),.35)
                    key.update(rec)
                    report['records'].append(key)
                    if q is None or 'count' not in key:continue
                    net=len(fixed)+len(q)
                    if (tau==0. and net>=72):
                        co=repair_uniform(np.r_[fixed,q])[0];r,ss=check(co)
                        if ss and ss<9-1e-9:
                            name=f"candidate_72_strict_{d}_{k}_{t}.csv"
                            key.update(candidate=gate(O/name,72,r),side=ss)
                            print('strict',key,flush=True)
                    if net>=72:
                        z=np.r_[fixed,q];dd=np.maximum(0.,-gap(z,z))
                        np.fill_diagonal(dd,0.)
                        refinements.append((float(np.sum(dd*dd)),z,key))
                if len(report['records'])%36==0:print('screened',len(report['records']),flush=True)
    report['best']={}
    for cost,z,key in sorted(refinements,key=lambda a:a[0])[:args.refinements]:
        rows,verified,stages=release(z,L);key.update(proposed_soft_energy=cost,refits=stages,repaired_side=verified)
        print('refit',key['donor'],key['cut'],key['trial'],key['allowed_overlap'],cost,verified,flush=True)
        if verified and 'side' not in report['best'] or verified and verified<report['best']['side']:
            report['best']=dict(side=verified,result=gate(O/'best_72.csv',72,rows),key=key)
    (O/'receipt.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--input',default='submission_13.csv')
    a.add_argument('--out',required=True)
    a.add_argument('--side',type=float,default=8.99975)
    a.add_argument('--trials',type=int,default=6)
    a.add_argument('--refinements',type=int,default=10)
    run(a.parse_args())
