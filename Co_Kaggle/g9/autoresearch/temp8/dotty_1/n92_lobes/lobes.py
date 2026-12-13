"""Coherent full-unit lobe relocations with persistent anti-core cuts."""
import argparse, csv, hashlib, itertools, json, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment,minimize
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact,participation,shear,N,ONE,ZERO
SRC=('run/seed1_2_structured_91.csv','advance_run/cycle11_structured_91.csv')
GOAL=9.99995
RAD=(.14,.22,.33)
PAD=.10
OPT=(410,520,675,900,1100)
def h(P):
    a=wrap(P[:,2]);return .5*(np.cos(a)-abs(np.sin(a)))
def dh(P):
    a=wrap(P[:,2]);return -.5*(np.sin(a)+np.sign(a)*np.cos(a))
def locks(P,pad=0.):
    H=h(P)+pad
    r={}
    for a in range(2):
        X=P[:,a];kn=np.sort(np.r_[X-H,X+H])
        ts=np.r_[kn,(kn[:-1]+kn[1:])*.5]
        for s in ts:
            g=tuple(map(int,np.flatnonzero((X-H<=s+2e-10)&(X+H>=s-2e-10))))
            if len(g)<10:continue
            for S in itertools.islice(itertools.combinations(g,10),256):
                j=np.asarray(S)
                gap=float(min(X[j]+H[j])-max(X[j]-H[j]))
                if gap>=-1e-8:r[a,S]=max(gap,r.get((a,S),0.))
    return r
def choose_disjoint(r,K):
    masks={key:sum(1<<int(i)for i in key[1]) for key in r}
    J=sorted(r,key=lambda k:(-r[k],k));p=[]
    # Exhaust top distinct cut sets rather than relying on one greedy order.
    # Select lexicographically by number, then persistence.
    def score(p):
        return (len(p),float(sum(r[x]for x in p)))
    best=[]
    for j in range(min(55,len(J))):
        q=[J[j]];m=masks[J[j]]
        for k in J:
            if m&masks[k]:continue
            m|=masks[k];q.append(k)
            if len(q)==K:break
        if score(q)>score(best):best=q
    return best
def chord_profile(P):
    """Exact breakpoints at any fixed floating pose, both axes."""
    a=abs(wrap(P[:,2]));co=np.cos(a);si=np.sin(a);H=.5*(co+si);D=.5*(co-si)
    ix=si>2e-10
    peaks=[]
    for k in (0,1):
        x=P[:,k]
        ts=np.r_[x-H,x+H,x-D,x+D]
        # At truly upright end lines pieces may only kiss along a boundary.
        # Evaluate both one-sided limits of each ordinate as well.
        t=np.r_[ts-3e-10,ts+3e-10]
        d=abs(t[:,None]-x[None,:])
        V=np.zeros(d.shape)
        V[:,ix]=np.clip(H[ix]-d[:,ix],0.,si[ix])/(co[ix]*si[ix])
        V[:,~ix]=(d[:,~ix]<.5-1e-11).astype(float)
        peaks.append(float(np.max(V.sum(axis=1))))
    return peaks
def topology(P,target):
    r=locks(P)
    old=[float(min(P[list(S),a]+h(P)[list(S)])-max(P[list(S),a]-h(P)[list(S)]))for a,S in target]
    t=choose_disjoint(r,12)
    return dict(blocked_actual=len(r),disjoint_actual=len(t),strongest_flat_span=max(r.values(),default=0.),
                all_chord_peak=chord_profile(P),targets_broken=int(sum(v<=0. for v in old)),target_residuals=old)
def plan(P,tr):
    radius=RAD[tr]
    base=h(P)
    actual=locks(P)
    lat=locks(P,pad=PAD+.04*tr)
    # Actual persistent cores first; only use latent cores when necessary
    # to drive more than one separated material region.
    obj={k:v+(.21 if k in actual else 0.)for k,v in lat.items()}
    J=choose_disjoint(obj,3)
    if len(J)<3:
        # A weaker source can have fewer disjoint exact cores. Broaden the
        # latent phase envelope, not the physical box or the unit squares.
        lat=locks(P,pad=.25)
        obj={k:v+(.21 if k in actual else 0.)for k,v in lat.items()}
        J=choose_disjoint(obj,3)
    if len(J)<3:raise RuntimeError('fewer than three independent current/latent core routes')
    targets=[];handles=[];K=[]
    l,b,r,t=bounds(P);half=max(r-l,t-b)/2
    new=P.copy()
    for c,(a,S)in enumerate(J):
        U=[]
        for i,j in itertools.permutations(S,2):
            D=P[i,:2]-P[j,:2]
            # Push into opposite transverse sides but avoid forcing a near
            # wall tile outward; prefer handles separated along the rail.
            di=max(0.,half-.57-P[i,a])
            dj=max(0.,half-.57+P[j,a])
            req=max(.16,base[i]+base[j]-D[a]+.13)
            if di+dj<req:continue
            move_i=float(np.clip(req*.5,max(0.,req-dj),min(di,req)))
            move_j=req-move_i
            overlap_pen=sum(max(0.,2.2-np.linalg.norm(P[i,:2]-P[z,:2]))+
                            max(0.,2.2-np.linalg.norm(P[j,:2]-P[z,:2]))for z in handles)*.08
            anchor_bias=(-.19 if i==56 and (a,S)in actual and abs(half*2-10.076834640183167)<1e-5 else 0.)
            U.append((req+.17*max(0.,2.7-abs(D[1-a]))+overlap_pen+anchor_bias,i,j,move_i,move_j))
        if not U:raise RuntimeError('no inboard opposite handle pair')
        z,i,j,move_i,move_j=min(U)
        handles.extend([i,j]);K.append((a,i,j));targets.extend([(a,i,1.,move_i),(a,j,-1.,move_j)])
    owns={}
    freeze=sorted(set(handles))
    assert len(freeze)==6
    avail=np.setdiff1d(np.arange(N),freeze)
    anchors=np.repeat([i for a,i,s,req in targets],4)
    distances=np.linalg.norm(P[anchors,None,:2]-P[None,avail,:2],axis=2)
    ii,jj=linear_sum_assignment(distances)
    assert np.array_equal(ii,np.arange(len(anchors)))
    for k,i in enumerate(handles):
        owns[i]=np.r_[i,avail[jj[k*4:k*4+4]]]
    return J,targets,K,owns
def kick(P,tr,mode,targets,owns):
    q=P.copy()
    for k,(a,i,s,req) in enumerate(targets):
        I=owns[i];z=P[I,:2].mean(0)
        dt=RAD[tr]*(.78+.22*(k%3)/2)
        # Compare exactly the same group footprints, rigid rotation
        # magnitudes and translations, with the opposite phase.
        qsign=s if not mode else -s
        direction=qsign*(1. if k%4<2 else -1.)
        th=dt*direction+0.
        c,t=math.cos(th),math.sin(th)
        rot=np.array([[c,t],[-t,c]])
        xy=(P[I,:2]-z)@rot+z
        dis=np.zeros(2);dis[a]=qsign*req
        dis[1-a]=(1 if k%3==0 else -1)*.075*(tr+1)
        shift=P[i,:2]+dis-xy[0]
        q[I,:2]=xy+shift;q[I,2]+=th
    return q
def pressure(P,C,W,power):
    f,r,peak=shear.value(P,ONE,ZERO,W)
    d=h(P);e=dh(P)
    for a,i,j in C:
        v=d[i]+d[j]+.007-P[i,a]+P[j,a]
        if v>0.:
            f+=power*v*v;z=2*power*v
            r[i,a]-=z;r[j,a]+=z;r[i,2]+=z*e[i];r[j,2]+=z*e[j]
    return f,r,peak
def candidate_new(P,already):
    r=locks(P)
    G=[]
    old=frozenset(already)
    for a,S in choose_disjoint(r,4):
        t=P[list(S),a];D=h(P)[list(S)]
        cost=(D[:,None]+D[None,:]+.007)-(t[:,None]-t[None,:])
        np.fill_diagonal(cost,np.inf)
        order=np.argsort(cost,axis=None)
        for k in order:
            i,j=np.unravel_index(k,cost.shape)
            q=(a,S[i],S[j]);b=(a,S[j],S[i])
            if q in old or b in old or b in G:continue
            G.append(q);break
    return G
def worker(args):
    i,tr,P=args
    target,handles,C,owns=plan(P,tr)
    E0=contact(P)
    out=[]
    for a in ('coherent_release','reversed_release'):
        q=kick(P,tr,a=='reversed_release',handles,owns)
        E1=contact(q)
        init=topology(q,target)
        release=dict(initial_geometry=init,disjoint_groups=len(owns),n_moved=len(set(np.concatenate(list(owns.values())))),
                     max_transverse_kick=float(np.max(abs(q[:,:2]-P[:,:2]))),event_new=len(E1-E0),event_lost=len(E0-E1),**participation(P,q))
        L0=bounds(P);Lb=max(L0[2]-L0[0],L0[3]-L0[1])
        WIDS=(max(10.075,Lb+.025),10.074,10.040,10.018,GOAL)
        persistent=C.copy()
        local=[]
        for z,(L,budget,w)in enumerate(zip(WIDS,OPT,(2.2,2.,1.4,1.3,1.25),strict=True)):
            if z>=1:
                persistent.extend(candidate_new(q,persistent))
            j=list(persistent)
            def f(x):
                a,g,v=pressure(x.reshape((N,3)),j,L,w);return a,g.ravel()
            opt=minimize(f,q.ravel(),jac=True,method='L-BFGS-B',
                         options=dict(maxiter=budget,ftol=1e-18,gtol=4e-10,maxls=38))
            q=center(opt.x.reshape((-1,3)))
            en,_,peak=shear.value(q,ONE,ZERO,L)
            repaired=shear.try_repair(q)
            r=dict(stage=z,L=L,en=en,peak=peak,fit_nit=int(opt.nit),pressure_cuts=[tuple(map(int,x))for x in persistent],
                   topology=topology(q,target))
            if repaired is not None:
                W,w0,k0,best= repaired
                r.update(legalizer_side=W,legalizer=best,exact_candidate_topology=topology(w0,target))
                local.append((r,w0,k0))
            else:local.append((r,None,None))
        legal=[j for j in local if j[1] is not None]
        if legal:
            bywidth=min(range(len(legal)),key=lambda j:legal[j][0]['legalizer_side'])
            def ts(q):
                r=q[0];t=r['exact_candidate_topology']
                return (-t['targets_broken'],t['disjoint_actual'],t['strongest_flat_span'],
                        max(t['all_chord_peak']),r['legalizer_side'])
            bytopo=min(range(len(legal)),key=lambda j:ts(legal[j]))
            snapshots=[('width',legal[bywidth])]
            if bytopo!=bywidth:snapshots.append(('topology',legal[bytopo]))
        else:snapshots=[]
        out.append((dict(arm=a,release=release,trace=[x[0]for x in local]),snapshots))
    return i,tr,dict(locks=[dict(axis=a,labels=S,originally_actual=bool((a,S)in locks(P)))for a,S in target],
                     handles=[tuple(map(int,x[:3]))for x in handles],groups={int(i):[int(x)for x in v]for i,v in owns.items()}),out
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source_root',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(n=N,width_goal=10.,test=GOAL,angles=RAD,active_lobes=6,units_per_lobe=5,arms=('coherent_release','reversed_release'),
              full_squares_everywhere=True,intermediate_legal_not_claimed=True,cores=2,continue_n92=False)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    shear.native(D)
    P=[];src=[]
    for path in SRC:
        [(n,raw)]=list(groups(z.source_root/path));assert n==N
        R=routes(n,raw);assert all(x['side']for x in R.values())
        src.append(dict(path=path,source_sha256=hashlib.sha256((z.source_root/path).read_bytes()).hexdigest(),routes=R))
        P.append(center(np.array(raw,float)))
    jobs=[(i,tr,p)for i,p in enumerate(P)for tr in range(len(RAD))]
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(worker,jobs))
    d=dict(spec=spec,source=src,runs=[])
    for i,tr,plan,rr in R:
        U=[]
        for r,v in rr:
            desc=[]
            for tag,(meta,q,L) in v:
                w=exact(q,L,D,f'seed{i}_{tr}_{r["arm"]}_{tag}')
                desc.append(dict(selection=tag,density_stage=meta['stage'],witness=w,topology=meta['exact_candidate_topology'],
                      move=participation(P[i],q),gain=bool(w['side'] is not None and w['side']<10.)))
            U.append(r|{'saved':desc})
        d['runs'].append(dict(seed=i,trial=tr,design=plan,arms=U))
    (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
