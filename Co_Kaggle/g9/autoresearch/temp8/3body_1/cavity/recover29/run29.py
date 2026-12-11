"""Blind C4/C2 reconstruction of 28+1; NEVER opens the 29-row group."""
import ctypes as C,sys,json,hashlib,time,math,io,csv
from pathlib import Path
from decimal import Decimal as DD
import numpy as np
from scipy.optimize import minimize,linear_sum_assignment
from scipy.spatial.distance import cdist
from donor import read28
from choose import align
from cavity import half
from transfer import length
from transfer_patch import verify,serialize
from refit import refit

GATE=5.9404501164
lib=C.CDLL(str(Path(__file__).parent/'kernel.so'));ptr=C.POINTER(C.c_double)
lib.loss.argtypes=[C.c_int,ptr,C.c_double,C.c_int,ptr,ptr];lib.loss.restype=C.c_double
def ev(p,L,m):
    p=np.ascontiguousarray(p,dtype=float);g=np.zeros_like(p);stat=np.zeros(2)
    f=lib.loss(len(p),p.ctypes.data_as(ptr),L,m,g.ctypes.data_as(ptr),stat.ctypes.data_as(ptr))
    return f,g,stat
ROT=[np.array([[round(np.cos(t)),round(np.sin(t))],[-round(np.sin(t)),round(np.cos(t))]]) for t in (0,np.pi/2,np.pi,3*np.pi/2)]
def expand(x,k):
    q=x[:-1].reshape(-1,3)
    return np.vstack([np.c_[q[:,:2]@ROT[j*4//k],q[:,2]+2*j*np.pi/k] for j in range(k)]+[np.array([[0,0,x[-1]]])])
def back(g,k):
    z=g[:-1].reshape(k,-1,3);v=np.zeros_like(z[0])
    for j in range(k):
        v[:,:2]+=z[j,:,:2]@ROT[j*4//k].T;v[:,2]+=z[j,:,2]
    return np.r_[v.ravel(),g[-1,2]]
def gradtest():
    rr=np.random.default_rng(411)
    result=[]
    for mode in [0,1]:
        maxerr=0
        for t in range(8):
            p=rr.uniform(-1.7,1.7,(7,3));d=rr.normal(size=p.shape);f,g,s=ev(p,3.,mode);h=1e-6
            fd=(ev(p+h*d,3.,mode)[0]-ev(p-h*d,3.,mode)[0])/(2*h)
            maxerr=max(maxerr,abs(fd-(g*d).sum()))
        assert maxerr<5e-5,(mode,maxerr);result.append(maxerr)
    return result
def derived_grid(p,mirror):
    # Derive a full-size alternative from the four donor corner banks:
    # nine 4-cycles of a 6x6 unit grid, remove the central orbit and one
    # (1.5,2.5) near-boundary orbit. Match donor labels to the remaining sites.
    xy=np.array([(x,y) for x in (-2.5,-1.5,-.5,.5,1.5,2.5) for y in (-2.5,-1.5,-.5,.5,1.5,2.5)])
    cut=np.array([.5,.5]);cut2=np.array([1.5,2.5 if not mirror else -2.5])
    drop=np.vstack([q@r for q in [cut,cut2] for r in ROT])
    xy=np.array([x for x in xy if not np.any(np.all(drop==x,axis=1))])
    # Match the seven donor 4-cycles against seven grid 4-cycles, selecting
    # the nearest rotation for each pair. The other three copies then follow.
    reps=[v for v in xy if v[0]<0 and v[1]>0];assert len(reps)==7
    rots=np.array([[v@r for r in ROT] for v in reps]);dist=np.linalg.norm(p[:,None,None,:2]-rots[None,:,:,:],axis=3)
    a,b=linear_sum_assignment(dist.min(2));sel=rots[b,dist[a,b].argmin(1)];return np.c_[sel,np.zeros(7)]
def seeds(p):
    z=align(p);z[:,:2]-=length(p)/2;base=z[:7].copy()
    pp=expand(np.r_[base.ravel(),0.],4)[:-1]
    ri,ci=linear_sum_assignment(cdist(pp[:,:2],z[:,:2]));assert cdist(pp[:,:2],z[:,:2])[ri,ci].max()<1e-6
    mats=[base,derived_grid(base,False),derived_grid(base,True)]
    jobs=[];rng=np.random.default_rng(62029)
    for k in [4,2]:
        for row in range(48):
            family=row%4
            if family==0:q=mats[0].copy()
            elif family in (1,2):q=mats[family].copy()
            else:q=.5*(mats[0]+mats[1+(row//4)%2])
            if k==2:q=np.r_[q,np.c_[q[:,:2]@ROT[1],q[:,2]+np.pi/2]]
            amp=[.025,.10,.26,.48,.7,.18][(row//4)%6]
            q[:,:2]+=rng.normal(0,amp,q[:,:2].shape)
            q[:,2]+=rng.normal(0,min(.55,amp),len(q))
            ca=(row//4)%3*np.pi/8+rng.normal(0,.015)
            jobs.append((k,row,family,np.r_[q.ravel(),ca]))
    return jobs,base
def prepare(src,out):
    out.mkdir(exist_ok=True,parents=True);p,bb=read28(src);jobs,_=seeds(p)
    digest=hashlib.sha256(b''.join(np.asarray(x,dtype='<f8').tobytes() for k,row,f,x in jobs)).hexdigest()
    o=dict(source_n=28,source_group_sha256=hashlib.sha256(bb).hexdigest(),donor_side=length(p),target=GATE,source_only_reader='stops after square_id 27 of n28',seed_count=len(jobs),seed_sha256=digest,stage_L=[5.99,5.928,GATE-2e-6],stage_maxfun=[110,270,240],gradient_check=gradtest(),plan='One baseline donor, two grid-rematch seeds and one half blend; same 96 starts, same per-stage L-BFGS-B caps and validation in both arms. Never inspect n29.')
    (out/'registration.json').write_text(json.dumps(o,indent=2));return jobs
def run(src,out,mode):
    p,bb=read28(src);jobs,base=seeds(p);reg=json.loads((out/'registration.json').read_text())
    assert reg['source_group_sha256']==hashlib.sha256(bb).hexdigest()
    source=align(p);source[:,:2]-=length(p)/2
    best=None;rows=[];t0=time.perf_counter()
    for k,row,family,x in jobs:
        x=x.copy();rr=[];best_z=None
        for L,num in zip(reg['stage_L'],reg['stage_maxfun']):
            def obj(x):
                f,g,s=ev(expand(x,k),L,mode);return f,back(g,k)
            res=minimize(obj,x,method='L-BFGS-B',jac=True,options={'maxiter':num,'maxfun':num,'ftol':1e-15,'gtol':3e-9,'maxls':22,'maxcor':12})
            x=res.x;poses=expand(x,k);f,g,s=ev(poses,L,mode)
            rr.append(dict(L=L,evals=res.nfev,pair_penetration=s[0],wall=s[1],loss=f))
            q=align(poses);q[:,:2]+=1e-6
            # Refit all 29 unit tiles at current bearings, permit independent
            # translation after the symmetry-constrained search.
            r=refit(q,6.6,.45,clearance=8e-8)
            if r is not None and (best_z is None or r[0]<best_z[0]):best_z=r
        rec=dict(k=k,row=row,family=int(family),stages=rr,hard_lp_side=None)
        if best_z is not None:
            v,q=best_z;rec['hard_lp_side']=v
            if best is None or v<float(best[0])+2e-6 or v<=GATE:
                candidate=serialize(q);ck=verify(candidate,29)
                if all(t['reason']=='ok' for t in ck.values()):
                    side=max(DD(t['side']) for t in ck.values())
                    # Orient/translate source onto conserved 4-copy donor labels;
                    # matching within identical squares only for robust movement.
                    q=q.copy();q[:,:2]-=q[:,:2].mean(0);sr=source.copy();sr[:,:2]-=sr[:,:2].mean(0)
                    d=cdist(sr[:,:2],q[:28,:2]);i,j=linear_sum_assignment(d)
                    rec['verified']=dict(side=str(side),v20=ck,sha256=hashlib.sha256(candidate).hexdigest(),match_center_rms=float(np.mean(d[i,j]**2)**.5),matched_centers_moved_ge_0p1=int((d[i,j]>=.1).sum()),matched_angles_changed_ge_2deg=int((np.abs((sr[i,2]-q[j,2]+np.pi/4)%(np.pi/2)-np.pi/4)>np.deg2rad(2)).sum()))
                    if best is None or side<best[0]:
                        best=(side,candidate,rec['verified'],k,row,family)
                        (out/f'best_{mode}.csv').write_bytes(candidate)
        rows.append(rec)
        if row%8==0:print(mode,k,row,None if best is None else float(best[0]),round(time.perf_counter()-t0,1),flush=True)
        (out/f'progress_{mode}.json').write_text(json.dumps({'done':len(rows),'best':None if best is None else [str(best[0]),best[3],best[4],best[5]]}))
    (out/f'arm_{mode}.json').write_text(json.dumps(dict(mode=mode,rows=rows,best=None if best is None else [best[2],*best[3:]],threshold_pass=bool(best and best[0]<=DD(str(GATE))),seconds=time.perf_counter()-t0)))
if __name__=='__main__':
    src,out=map(Path,sys.argv[1:3])
    if sys.argv[3]=='prepare':prepare(src,out)
    else:run(src,out,int(sys.argv[3]))
