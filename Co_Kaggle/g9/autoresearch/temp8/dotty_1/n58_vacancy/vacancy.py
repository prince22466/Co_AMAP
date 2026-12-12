"""Simultaneous full-unit vacancy migration after a double chord-hitting cut."""
import argparse, csv, hashlib, json, math
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, linprog, milp
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull,cKDTree
from autoresearch.temp8.dotty_1.n58_chord_disjunction.cuts import SEEDS,inp,raw_cuts,core_def
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,wrap,gaps
W=7.99995
KILLS=(8,10,12)
GRID_ANGLES=22
GUARD=3e-8
BOXPAD=1.6e-6
CANDIDATE_CEILING=650
CORNERS=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
def square(a):
    c,s=np.cos(a),np.sin(a)
    return CORNERS@np.array([[c,s],[-s,c]])
def pick(p,k,seed):
    D=np.linalg.norm(p[None,:,:2]-p[:,None,:2],axis=2)
    S=[np.array(s) for j in (0,1)for s in raw_cuts(p,j)]
    count=np.asarray([u for u in S],dtype=int)
    rng=np.random.default_rng(515095+seed*3145+2737*k)
    j=[];lock=np.full(len(p),True)
    R=np.array([2]*len(S))
    while np.any(R>0):
        v=np.bincount(count[R>0].ravel(),minlength=len(p)).astype(float)
        v[~lock]=-20
        # Spread simultaneous cuts before releasing their connected shoulders.
        reach=np.minimum(D[:,j].min(1),5.)*.17 if j else 0
        i=int(np.argmax(v+reach+.12*rng.random(len(p))))
        assert v[i]>0
        if len(j)>=k:
            U=np.unique(count)
            B=[tuple(c)for c in combinations(map(int,U),k)
               if np.all(np.isin(count,c).sum(axis=1)>=2)]
            if not B: raise RuntimeError(f'no {k}-label double cover')
            j=list(max(B,key=lambda r:(min(D[a,b]for a,b in combinations(r,2)),tuple(-x for x in r))))
            R[:]=0
            break
        j.append(i);lock[i]=False
        R-=np.any(count==i,axis=1)
    blockers=j.copy()
    while len(j)<k:
        a=blockers[(len(j)-len(blockers))%len(blockers)]
        cost=(D[a]+.11*rng.random(len(p))).copy()
        cost[~lock]=np.inf
        i=int(np.argmin(cost));j.append(i);lock[i]=False
    j=np.array(j);rot=(1+(seed+k//2)%3)*np.pi/2
    hx,hy=np.cos(rot),np.sin(rot)
    shifted=p[j,:2]@np.array([[hx,hy],[-hy,hx]])
    cost=((shifted[:,None,:]-p[None,:,:2])**2).sum(2)
    i,u=linear_sum_assignment(cost)
    c=np.asarray(u,dtype=int)
    assert len(set(c))==k
    return dict(blockers=blockers,target=j,control=c,sets=S,
                target_diameter=float(D[np.ix_(j,j)].max()),control_diameter=float(D[np.ix_(c,c)].max()))
def host(q):
    n=len(q);p=q.copy();i,j=np.triu_indices(n,1)
    A=np.c_[np.cos(p[:,2]),np.sin(p[:,2])];B=np.c_[-A[:,1],A[:,0]]
    U=np.stack((A[i],B[i],A[j],B[j]),axis=1)
    dot=np.einsum('pi,pki->pk',p[j,:2]-p[i,:2],U)
    k=abs(dot).argmax(axis=1)
    T=U[np.arange(len(i)),k]*np.where(dot[np.arange(len(i)),k]>=0.,1.,-1.)[:,None]
    g=.5*(1+abs(np.sin(p[i,2]-p[j,2]))+abs(np.cos(p[i,2]-p[j,2])))+GUARD
    width=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
    matrix=[];rhs=[]
    for z,a,b,val in zip(T,i,j,g,strict=True):
        row=np.zeros(2*n+1);row[2*a:2*a+2]=z;row[2*b:2*b+2]=-z
        matrix.append(row);rhs.append(-val)
    for k in range(2*n):
        row=np.zeros(2*n+1);row[k]=1.;row[-1]=-1.
        matrix.append(row);rhs.append(p.ravel()[k+k//2])
        row=np.zeros(2*n+1);row[k]=-1.;row[-1]=-1.
        matrix.append(row);rhs.append(-p.ravel()[k+k//2])
    c=np.r_[np.zeros(2*n),1.]
    space=[(-W/2+w+BOXPAD,W/2-w-BOXPAD) for w in np.repeat(width,2)]
    ans=linprog(c,A_ub=np.asarray(matrix),b_ub=np.asarray(rhs),bounds=space+[(0.,.07)],
                method='highs',options={'threads':1})
    if not ans.success:return None,dict(status=int(ans.status),msg=ans.message)
    p[:,:2]=ans.x[:-1].reshape((n,2))
    _,e=gaps(p)
    assert max(e,default=0.)<8e-8
    return p,dict(status=0,center_max_move=float(ans.x[-1]),depth=[core_def(p,k)for k in (0,1)])
def cross(v,w):
    return v[...,0]*w[...,1]-v[...,1]*w[...,0]
def vertices(P,Q,a):
    h=.5*(abs(math.cos(a))+abs(math.sin(a)))
    lim=W/2-h-BOXPAD
    center_rect=np.array([[-lim,-lim],[lim,-lim],[lim,lim],[-lim,lim]])
    sh=square(a)
    hull=[center_rect]
    for base,c in zip(P,Q,strict=True):
        V=(c[:,None,:]+sh[None,:,:]).reshape((-1,2))
        H=ConvexHull(V)
        hull.append(V[H.vertices]+base[:2])
    S=np.concatenate(hull)
    T=np.concatenate([np.roll(z,-1,axis=0)for z in hull])
    v=T-S
    i,j=np.triu_indices(len(S),1)
    D=S[j]-S[i]
    de=cross(v[i],v[j])
    ok=abs(de)>1e-12
    i,j,D,de=i[ok],j[ok],D[ok],de[ok]
    ts=cross(D,v[j])/de;us=cross(D,v[i])/de
    ok=(ts>=-2e-10)&(ts<=1.+2e-10)&(us>=-2e-10)&(us<=1.+2e-10)
    r=S[i[ok]]+ts[ok,None]*v[i[ok]]
    out=np.r_[S,(S+T)/2,r]
    out=out[np.all(abs(out)<=lim+2e-8,axis=1)]
    return out,lim
def margin(P,X,a,lim):
    z=X[:,None,:]-P[None,:,:2]
    c,s=np.cos(P[:,2]),np.sin(P[:,2]);u,v=math.cos(a),math.sin(a)
    own=np.maximum(abs(z[:,:,0]*c+z[:,:,1]*s),abs(z[:,:,1]*c-z[:,:,0]*s))
    new=np.maximum(abs(z[:,:,0]*u+z[:,:,1]*v),abs(z[:,:,1]*u-z[:,:,0]*v))
    h=.5*(1+abs(np.cos(a-P[:,2]))+abs(np.sin(a-P[:,2])))
    return np.minimum(np.min(np.maximum(own,new)-h,axis=1),np.min(lim-abs(X),axis=1))
def cloud(P,old):
    atlas=[square(p[2])for p in P]
    angles=np.unique(np.r_[np.linspace(-np.pi/4,np.pi/4,GRID_ANGLES,endpoint=False),wrap(old[:,2])])
    data=[];scores=[];near=[];conditional=[]
    # Only admissible clipped support polygons govern the true candidates;
    # interior samples thicken every discovered translation component.
    offs=np.c_[np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)]
    for a in angles:
        v,lim=vertices(P,atlas,float(a))
        score=margin(P,v,float(a),lim)
        edge= v[score>-.001]
        if len(edge)>0:
            e=np.concatenate([edge[:,None,:]+s*offs[None,:,:]for s in (2e-5,.007,.035)],axis=1).reshape((-1,2))
        else:e=np.empty((0,2))
        g=(np.mgrid[-lim:lim:.12,-lim:lim:.12]).reshape((2,-1)).T
        X=np.r_[v,e,g,old[:,:2]]
        score=margin(P,X,float(a),lim)
        i=int(np.argmax(score))
        near.append([*X[i],float(a),float(score[i])])
        good=score>=-1.6e-8
        data.extend([*z,float(a)]for z in X[good])
        scores.extend(score[good])
        conditional.append(dict(angle=float(a),vertices_sampled=len(v),full_candidate_points=int(good.sum()),best_margin=float(score[i])))
    if not data:return np.empty((0,3)),near,conditional,0
    S=np.asarray(data);M=np.asarray(scores)
    # Diagram sampling is a lower bound for multiple entrants, not a proof of
    # finite candidate completeness. Keep one largest-clearance pose per bin.
    ix=np.argsort(-M,kind='stable')
    U=np.c_[np.rint(S[:,:2]/.08),np.rint(S[:,2]/.11)]
    seen=set();order=[]
    for i in ix:
        key=tuple(map(int,U[i]))
        if key in seen:continue
        seen.add(key);order.append(i)
    order=order[:CANDIDATE_CEILING]
    return S[order],near,conditional,len(S)
def conflict(P):
    ix,g=gaps(P)
    return ix[g>1e-8]
def reentry(S,k):
    n=len(S)
    if n==0:return np.empty((0,3)),dict(n=0,status=0,mip_upper=0)
    E=conflict(S)
    if not len(E):
        return S[:k],dict(n=min(k,n),status=0,mip_upper=n)
    A=coo_matrix((np.ones(2*len(E)),(np.repeat(np.arange(len(E)),2),E.ravel())),shape=(len(E),n)).tocsc()
    sol=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1.),
             constraints=[LinearConstraint(A,-np.inf,1.),LinearConstraint(np.ones((1,n)),0,k)],
             options={'time_limit':4.,'mip_rel_gap':0.,'threads':1})
    if sol.x is None:return np.empty((0,3)),dict(n=0,status=int(sol.status),mip_upper=None)
    b=np.rint(sol.x).astype(bool);i,j=E.T
    assert not (b[i]&b[j]).any()
    return S[b],dict(n=int(b.sum()),status=int(sol.status),mip_upper=None if not hasattr(sol,'mip_dual_bound') or sol.mip_dual_bound is None else -float(sol.mip_dual_bound))
def job(data):
    seed,p,k=data
    d=pick(p,k,seed)
    arms=[]
    for arm,drop in (('released_control',d['control']),('double_chord_cut',d['target'])):
        keep=np.setdiff1d(np.arange(len(p)),drop)
        ref=p[drop]
        h,z=host(p[keep])
        rec=dict(arm=arm,removed=[int(i)for i in drop],
                 hits=[int(np.count_nonzero(np.isin(S,drop)))for S in d['sets']],
                 host=z,control_diameter=d['control_diameter'],target_diameter=d['target_diameter'])
        if h is None:arms.append((rec,None,None));continue
        S,near,details,raw=cloud(h,ref)
        q,m=reentry(S,k)
        full=np.r_[h,q]
        rec.update(material_count=len(full),raw_candidates=raw,distinct_pose_candidates=len(S),candidate_angles=details,
                   reentry=m,first_blocker_ids=d['blockers'])
        if len(q):
            dist=np.linalg.norm(q[:,None,:2]-ref[None,:,:2],axis=2)
            v=np.argmin(dist,axis=1)
            rec.update(max_migration_nearest_old=float(dist.min(axis=1).max()),
                       angle_changes_gt10=int(np.count_nonzero(abs(wrap(q[:,2]-ref[v,2]))>=np.pi/18)),
                       relocs_gt_025=int(np.count_nonzero(dist.min(axis=1)>=.25)))
        nominee=None
        if len(full)==55:
            # One prospective extra only after the actual 55-material gate;
            # choose against the entire jointly migrated material, not the
            # original vacancy. Do not start a fit on the negative slice.
            e0=min(near,key=lambda n:-margin(full,np.asarray(n[:2]).reshape((1,2)),n[2],
                                  W/2-.5*(abs(np.sin(n[2]))+abs(np.cos(n[2])))-BOXPAD)[0])
            Q=np.r_[full,np.array(e0[:3])[None,:]]
            e,g=gaps(Q);v=np.maximum(g,0.)
            dep=[core_def(Q,j)for j in (0,1)]
            rec['full_size_soft_gate']=dict(peak=float(v.max(initial=0.)),square_sum=float(v@v),depth=dep,
                pass_prereq=bool(v.max(initial=0.)<=.06 and v@v<=.02 and max(dep)<=7))
            if rec['full_size_soft_gate']['pass_prereq']:nominee=Q
        arms.append((rec,full,nominee))
    return seed,k,arms
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed_root',type=Path);a.add_argument('out',type=Path);a.add_argument('--removals',nargs='+',type=int,default=KILLS);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(goal_n=56,side=W,remove_counts=z.removals,columns='full unit centers, near-full folded angle range + removed bearings',
              sampled_angle_base=GRID_ANGLES,pose_cap=CANDIDATE_CEILING,mip_seconds=4.,cores=2,
              control='same removal count reflected, then exact same polygon/signed SAT pipeline',no_fitter_after_failed_gate=True)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    P=[];refs=[]
    for k in SEEDS:
        raw,q,diag=inp(z.seed_root/k)
        P.append(q);refs.append(dict(path=k,exact=diag))
    allout=dict(spec=spec,source=refs,runs=[])
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(job,[(i,q,k)for i,q in enumerate(P)for k in z.removals]))
    for i,k,arms in R:
        memory=[]
        for r,q,nom in arms:
            if q is not None:
                cert=exact(q+[W/2,W/2,0.],W,D,f'seed{i}_{k}_{r["arm"]}')
                if cert['side'] is not None:assert cert['side']<W
                r['witness']=cert
                r['certified_strict_gain']=bool(cert['side'] is not None and cert['side']<8. and cert['n']>=56)
            if nom is not None:r['nominee_unverified_full_count']=nom.tolist()
            memory.append(r)
        allout['runs'].append(dict(seed=i,removed_count=k,arms=memory))
    (D/'receipt.json').write_text(json.dumps(allout,indent=2)+'\n')
if __name__=='__main__':main()
