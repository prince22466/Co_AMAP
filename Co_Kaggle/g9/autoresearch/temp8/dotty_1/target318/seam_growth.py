"""Target n318: seam opening and cohort growth from owned S13 n307/n308."""
import argparse,csv,hashlib,io,json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scipy.optimize import minimize,linprog
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import pandas as pd
from autoresearch.common.geometry import groups,bounds,side
from autoresearch.common.score_official import verify
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,scaled_loss,exact,save_rows
from autoresearch.temp8.dotty_1.chain_certificate import chains,diagnostic
N=318
GOAL=17.9844
STRICT=18.
DONORS=(307,308)
BRANCHES=4
BOXES=(18.180,18.112,18.061,18.022,18.001,GOAL)
RADII=(.43,.59,.78,.91,1.,1.)
CAPS=(450,550,750,950,1250,1550)
P=3e-8
def folds(a):return abs((a+np.pi/4)%(np.pi/2)-np.pi/4)
def four_paths(r):
    n=len(r)
    raw=[tuple(map(str,x))for x in r]
    s=io.StringIO();w=csv.writer(s);w.writerow(('x','y','angle'));w.writerows(raw);text=s.getvalue()
    ans={}
    for mode in ('decimal','float_repr','pandas_round_trip','pandas_default'):
        if mode=='decimal':y=raw
        elif mode=='float_repr':y=[tuple(repr(float(v))for v in x)for x in raw]
        else:
            t=pd.read_csv(io.StringIO(text),float_precision='round_trip' if mode=='pandas_round_trip' else None).to_csv(index=False)
            y=[tuple(z[k]for k in ('x','y','angle'))for z in csv.DictReader(io.StringIO(t))]
        _,score,L,why=verify((n,y));ans[mode]=dict(side=L,score=score,reason=why)
    return ans
def four(q):
    v=four_paths([[format(float(a),'.17g')for a in x]for x in q])
    L=max(float(z['side'])for z in v.values())if all(z['side']for z in v.values())else None
    return L,v
def tilt_measure(p,L):
    a=folds(p[:,2]);w=np.cos(a)+np.sin(a)
    M=float(np.sum((w-1)/(w+1)))
    ok= L < 18. and M>=len(p)-math.floor(L)*L-1e-8
    return dict(mean_deg=float(np.rad2deg(a.mean())),above_halfdeg=int(np.sum(a>np.deg2rad(.5))),
                credit=M,needed=len(p)-math.floor(L)*L,necessary_pass=bool(ok))
def seam_contacts(p):
    xy=p[:,:2];f=folds(p[:,2]);pairs=cKDTree(xy).query_pairs(1.58,output_type='ndarray')
    i,j=pairs.T
    af=f[i];bf=f[j]
    v=(af>.09) != (bf>.09)
    v|=(abs(p[i,2]-p[j,2])>.37)&(abs(af-bf)>.04)
    E=pairs[v]
    assert len(E)>35
    i,j=E.T
    m=.5*(xy[i]+xy[j])
    normal=xy[j]-xy[i]
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    return E,m,normal
def wound(p,m,n,L,tr):
    xy=p[:,:2];d=xy[:,None,:]-m[None,:,:]
    along=np.sum(d*n,axis=-1);across=(d[:,:,0]*n[None,:,1]-d[:,:,1]*n[None,:,0])
    profile=np.tanh(along/.32)*np.exp(-.5*((along/1.26)**2+(across/(1.22+.16*(tr%2)))**2))
    peak=(.23,.33,.41,.29)[tr%4]
    f=peak*np.einsum('nx,xk->nk',profile,n)
    gnorm=np.linalg.norm(f,axis=1)
    f*=np.minimum(1.,.51/np.maximum(gnorm,1e-10))[:,None]
    wall=np.min(np.minimum(xy,L-xy),axis=1)
    a=np.clip(wall/1.55,0.,1.)
    # Diffuse crack displacement through actual contacting donors without
    # allowing a common enclosing-wall motion.
    z=cKDTree(xy).query_pairs(1.43,output_type='ndarray');u,v=z.T
    deg=np.bincount(np.r_[u,v],minlength=len(p))
    M=diags(1.+.62*deg+1.6*(1.-a))-.62*coo_matrix((np.ones(2*len(z)),(np.r_[u,v],np.r_[v,u])),shape=(len(p),len(p))).tocsc()
    out=p.copy();out[:,:2]+=a[:,None]*spsolve(M.tocsc(),f)
    return out
def seed_from(p,L,n,tr):
    rng=np.random.default_rng(515231+1779*n+15125*tr)
    p=p.copy();p[:,:2]+=.5*(BOXES[0]-L)
    E,m,normal=seam_contacts(p)
    # Anchor entrances at distinct axis/tilt interfaces. The scout moves a
    # local crack first; the entrant radius is measured in the altered donor.
    size=N-n
    ids=[]
    vacancy=rng.uniform(0.,1.,len(E))
    pole=np.array([BOXES[0]*.5,BOXES[0]*.5])
    # Bias selection toward both signs/halves of the donor's main oblique band.
    scores=vacancy+.14*np.minimum(np.linalg.norm(m-pole,axis=1),8.)/8.
    prior_distance=np.full(len(E),3.)
    for step in range(size):
        priority=scores+.65*np.minimum(prior_distance,3.)
        priority[prior_distance<.82]=-np.inf
        index=int(np.argmax(priority));assert np.isfinite(priority[index]);ids.append(index)
        gap=np.linalg.norm(m-m[index],axis=1)
        prior_distance=np.minimum(prior_distance,gap)
    anchors=m[ids];nn=normal[ids]
    qq=wound(p,anchors,nn,BOXES[0],tr)
    seats=[]
    layers=[]
    for k,i in enumerate(ids):
        a,b=E[i]
        donor_A=qq[a];donor_B=qq[b];s1=anchors[k]
        contact=.5*(donor_A[:2]+donor_B[:2])
        t=np.array([-nn[k,1],nn[k,0]])
        c=np.array([contact+u*nn[k]+v*t for u in (-.22,-.11,0.,.11,.22) for v in (-.38,-.20,0.,.20,.38)])
        aa=np.array([0.,donor_A[2],donor_B[2],.5*(donor_A[2]+donor_B[2]),np.sign(donor_A[2]+donor_B[2])*.23])
        c=np.repeat(c,len(aa),axis=0);aa=np.tile(aa,len(c)//len(aa))
        ix=cKDTree(qq[:,:2]).query_ball_point(contact,2.1)
        old=qq[ix]
        d=c[:,None,:]-old[None,:,:2]
        U=np.stack((np.cos(aa),np.sin(aa)),axis=1);V=np.c_[-U[:,1],U[:,0]]
        v0=np.stack((np.cos(old[:,2]),np.sin(old[:,2])),axis=1);v1=np.c_[-v0[:,1],v0[:,0]]
        x0=np.maximum(abs(np.einsum('mni,mi->mn',d,U)),abs(np.einsum('mni,mi->mn',d,V)))
        x1=np.maximum(abs(np.einsum('mni,ni->mn',d,v0)),abs(np.einsum('mni,ni->mn',d,v1)))
        a0=aa[:,None]-old[None,:,2];prof=abs(np.cos(a0))+abs(np.sin(a0))
        sep=np.maximum(x0-.5*(RADII[0]+prof),x1-.5*(1+RADII[0]*prof))
        obj=np.square(np.minimum(sep,0.)).sum(1)
        if seats:
            g=pair_gaps(c,aa,np.asarray(seats)[:,:2],np.asarray(seats)[:,2])+1-RADII[0]
            obj+=4*np.square(np.minimum(g,0)).sum(1)
        obj+=rng.uniform(0.,.00005,len(obj))
        j=int(np.argmin(obj));seats.append([*c[j],aa[j]]);layers.append(float(obj[j]))
    return np.r_[qq,np.asarray(seats)],np.r_[p,np.asarray(seats)],np.asarray(ids),layers, float(np.max(np.linalg.norm(qq[:,:2]-p[:,:2],axis=1)))
def fit(p,n,tr,arm):
    q=p.copy(); trace=[]
    old=BOXES[0]
    for i,(L,size,it) in enumerate(zip(BOXES,RADII,CAPS,strict=True)):
        q[:,:2]+=.5*(L-old);old=L
        sizes=np.r_[np.ones(n),np.full(N-n,size)]
        calls=0
        def f(z):
            nonlocal calls
            calls+=1
            q0,dg,_=scaled_loss(z,L,sizes)
            return q0,dg
        # Early growing entrants remain within the donor's angular family, but
        # no geometry is frozen and all orientation trust is released at full size.
        if i<2:
            a=q[:,2].copy()
            box=[(-np.inf,np.inf),(-np.inf,np.inf),(-np.inf,np.inf)]*N
            for j in range(N):
                if folds(a[j])>.10:box[j*3+2]=(a[j]-.25,a[j]+.25)
        else:box=None
        r=minimize(f,q.ravel(),jac=True,method='L-BFGS-B',bounds=box,
                   options=dict(maxiter=it,maxfun=2*it,gtol=4e-10,ftol=1e-17,maxls=38))
        q=r.x.reshape(-1,3)
        f0,_,peak=scaled_loss(r.x,L,sizes)
        trace.append(dict(L=L,size=size,loss=f0,max_depth=peak,calls=calls,iter=int(r.nit)))
    assert np.min(sizes)==1.
    cert,ps,R=exact(q)
    if cert is not None:
        cert,four_v=four(R)
    else:four_v={}
    trial=dict(n_donor=n,variant=tr,arm=arm,trace=trace,certificate=cert,v20=four_v,tilt=tilt_measure(q,GOAL),
              grid_chains=len(chains(q,18,GOAL)),local_chain_bound=diagnostic(q,18,GOAL,.005,.005))
    return q,R,trial
def local_fit(p,L,r=.095):
    n=len(p);D=2*n
    a=p[:,2];xy=p[:,:2]
    h=np.repeat(.5*(abs(np.cos(a))+abs(np.sin(a)))+P,2)
    lo=np.maximum(h,xy.ravel()-r);hi=np.minimum(L-h,xy.ravel()+r)
    if np.any(lo>hi):return None
    I,J=cKDTree(xy).query_pairs(np.sqrt(2)+2*np.sqrt(2)*r+1e-8,output_type='ndarray').T
    V=np.c_[np.cos(a),np.sin(a)];W=np.c_[-V[:,1],V[:,0]]
    axes=np.stack((V[I],W[I],V[J],W[J]),axis=1)
    d=np.einsum('pa,pla->pl',xy[J]-xy[I],axes)
    k=abs(d).argmax(1);m=len(I);unit=axes[np.arange(m),k]*np.sign(d[np.arange(m),k])[:,None]
    support=.5*(1+abs(np.sin(a[J]-a[I]))+abs(np.cos(a[J]-a[I])))+P
    A=coo_matrix((np.c_[unit,-unit].ravel(),(np.repeat(np.arange(m),4),np.c_[2*I,2*I+1,2*J,2*J+1].ravel())),shape=(m,D)).tocsc()
    r=linprog(np.zeros(D),A_ub=A,b_ub=-support,bounds=list(zip(lo,hi)),method='highs',
              options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1})
    if not r.success:return None
    return np.c_[r.x.reshape(n,2),a]
def partial(q,L,drops=14):
    idx=np.arange(len(q));r=q.copy()
    removed=[]
    for e in range(drops+1):
        R=local_fit(r,L)
        if R is not None:
            v,V=four(R)
            if v is not None and v<L+1e-9:return dict(n=len(r),side=v,removed=removed,verification=V),R
        if e==drops:break
        g=pair_gaps(r[:,:2],r[:,2],r[:,:2],r[:,2]);np.fill_diagonal(g,0.)
        h=.5*(abs(np.sin(r[:,2]))+abs(np.cos(r[:,2])))+.0001
        wall=np.maximum(0.,h[:,None]-np.minimum(r[:,:2],L-r[:,:2]))
        value=np.square(np.minimum(g,0.)).sum(1)+2*np.square(wall).sum(1)
        j=int(np.argmax(value));removed.append(int(idx[j]));r=np.delete(r,j,axis=0);idx=np.delete(idx,j)
    return dict(n=None,side=None,removed=removed),None
def trial(xx):
    n,tr,arm,p,L=xx
    a,b,w,e,peak=seed_from(p,L,n,tr)
    s=a if arm=='wound' else b
    raw,R,d=fit(s,n,tr,arm)
    d.update(interface_seed_ids=w.tolist(),entrant_raw_penalty=e,max_donor_wound=peak)
    return d,raw,R
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(n=N,strict=STRICT,stretch=GOAL,donors=DONORS,target_poses_opened=False,branches=BRANCHES,boxes=BOXES,entrant_radii=RADII,
              iteration_caps=CAPS,minimum_continue_count=312,final_state_must_retain_tilt_credit_to_continue=True)
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    src={}
    # Stop row reading at the first new n group after the final donor, without
    # using or looking for any target pose. 318 is an intentional grid fallback.
    for n,r in groups(z.baseline):
        if n>max(DONORS):break
        if n in DONORS:src[n]=r
    assert tuple(sorted(src))==DONORS
    P0={}
    d=dict(spec=spec,baseline_sha256=hashlib.sha256(z.baseline.read_bytes()).hexdigest(),donors={},runs=[],best={},partial=[])
    f=o/'receipt.json'
    for n,rows in src.items():
        cert=verify((n,rows));assert cert[2] is not None
        four0=four_paths(rows)
        d['donors'][n]=dict(exact_side=cert[2],routes=four0)
        q,L=center(np.asarray(rows,float));P0[n]=(q,L)
    f.write_text(json.dumps(d,indent=2)+'\n')
    finals=[]
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,q,R in pool.map(trial,[(n,t,arm,*P0[n])for t in range(BRANCHES)for n in DONORS for arm in ('wound','matched')]):
            d['runs'].append(record);k=record['arm'];L=record['certificate']
            if L is not None and L<d['best'].get(k,99.):
                d['best'][k]=L
                save_rows(o/f'{k}_best318.csv',R)
            if L is not None and L<18.-1e-10:
                save_rows(o/f"offer_{k}_{record['n_donor']}_{record['variant']}.csv",R)
            finals.append((record,q))
            print(record['n_donor'],record['variant'],k,L,record['trace'][-1]['loss'],record['tilt']['credit'],flush=True)
            f.write_text(json.dumps(d,indent=2)+'\n')
    for key in ('wound','matched'):
        pool=[(row,q)for row,q in finals if row['arm']==key]
        for j,(row,q) in enumerate(sorted(pool,key=lambda z:z[0]['trace'][-1]['loss'])[:2]):
            stem=f"{row['arm']}_{row['n_donor']}_{row['variant']}"
            for L in (GOAL,STRICT-.000001):
                p,R=partial(q+(L-GOAL)*np.array([.5,.5,0.]),L)
                p.update(source=stem,bound=L)
                d['partial'].append(p)
                print('partial',stem,L,p['n'],p['side'],flush=True)
                if R is not None:save_rows(o/f'partial_{stem}_{int(round(L*1e5))}.csv',R)
            f.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
