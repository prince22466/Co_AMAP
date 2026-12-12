"""Blind S13 n54→55: rebuild both diagonal strands and exchange the stair inventory."""
import argparse, csv, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,bounds,save_candidates,side
from autoresearch.common.score_official import verify
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps
from autoresearch.temp8.dotty_1.vacancy_relax import residual,repair_fixed_axis,repair_uniform
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.connected import change
M=2e-8
BLIND_N55=7.945771007503920
GATE=8.-.90*(8.-BLIND_N55)
ARMS=('direct','ribbon17','ribbon18','ribbon19','ribbon16','ribbon15','ribbon14')
def save_rows(path,p):
    save_candidates(path,{len(p):[[format(float(v),'.17g') for v in x] for x in p]})
def center(p):
    q=p.copy()
    l,b,r,t=bounds(p.tolist());L=max(r-l,t-b)
    q[:,:2]+= np.array([-.5*(r+l),-.5*(t+b)])
    return q,L
def version(p,box,radii):
    return scaled_loss(p.ravel(),box,radii)
def scaled_loss(z,L,sz):
    p=z.reshape(-1,3)
    xy,a=p[:,:2],p[:,2]
    h=.5*sz
    c,s=np.cos(a),np.sin(a)
    w=h*(abs(c)+abs(s))
    dw=h*(-s*np.sign(c)+c*np.sign(s))
    lo=np.maximum(0.,w[:,None]+M-xy)
    hi=np.maximum(0.,w[:,None]+M+xy-L)
    G=np.c_[2*(hi-lo),2*(lo+hi).sum(1)*dw]
    f=np.sum(lo**2+hi**2)
    peak=max(lo.max(),hi.max())
    pairs=cKDTree(xy).query_pairs(1.95,output_type='ndarray')
    if not len(pairs):return float(f),G.ravel(),float(peak)
    i,j=pairs.T
    U=np.c_[c,s]
    V=np.c_[-s,c]
    axes=np.stack((U[i],V[i],U[j],V[j]),axis=1)
    sprime=np.stack((V[i],-U[i],V[j],-U[j]),axis=1)
    d=xy[j]-xy[i]
    u=np.einsum('pi,pki->pk',d,axes)
    ang=a[j]-a[i]
    C,S=np.cos(ang),np.sin(ang)
    alpha=abs(C)+abs(S);dalpha=-S*np.sign(C)+C*np.sign(S)
    right=h[i]+h[j]*alpha
    left=h[j]+h[i]*alpha
    spare=np.c_[right,right,left,left]+M-abs(u)
    ids=np.arange(len(i)); k=spare.argmin(axis=1)
    overlap=np.maximum(0.,spare[ids,k]);weight=2*overlap
    coeff=-weight*np.sign(u[ids,k])
    delt=coeff[:,None]*axes[ids,k]
    turn=coeff*np.einsum('pi,pi->p',d,sprime[ids,k])
    ds=weight*dalpha*np.where(k<2,h[j],h[i])
    n=len(p)
    for m in (0,1):
        G[:,m]+=np.bincount(j,weights=delt[:,m],minlength=n)-np.bincount(i,weights=delt[:,m],minlength=n)
    G[:,2]+=np.bincount(i,weights=-ds+np.where(k<2,turn,0.),minlength=n)
    G[:,2]+=np.bincount(j,weights=ds+np.where(k>=2,turn,0.),minlength=n)
    return float(f+overlap@overlap),G.ravel(),float(max(peak,overlap.max()))
def sanity():
    rng=np.random.default_rng(8149)
    p=np.c_[rng.uniform(.4,2.4,(12,2)),rng.uniform(-1,1,12)]
    n=len(p);h=rng.uniform(.65,1.,n);x=p.ravel();D=rng.normal(size=len(x))
    F,G,_=scaled_loss(x,2.77,h)
    R=abs((scaled_loss(x+1e-7*D,2.77,h)[0]-scaled_loss(x-1e-7*D,2.77,h)[0])/2e-7-D@G)
    assert R<1e-7
    f,g,ps=scaled_loss(x,2.77,np.ones(n));f0,g0,ps0=residual(x,2.77)
    assert abs(f-f0)<1e-10 and np.max(abs(g-g0))<1e-10 and abs(ps-ps0)<1e-10
    return R
def decompose(p):
    a=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    indices=abs(a)>.05
    theta=float(np.median(a[indices]))
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    axes=p[~indices].copy();pts=p[indices,:2]@rot
    rows=np.argsort(pts[:,1]).reshape(8,2)
    rows=rows[np.arange(8)[:,None],np.argsort(pts[rows,0],axis=1)]
    return axes,pts[rows[:,0]],pts[rows[:,1]],theta,rot
def shift_profile(src,nid,rng,k,amp,trial):
    # All sites move collectively: new centers come from inverted cumulative
    # arclength, not an extra center picked from an empty position.
    mu=np.linspace(0,1,len(src))
    vs=np.linspace(0,1,nid)
    bend=.11*np.sin(np.pi*vs)*(1 if (k+trial)%2 else -1)
    vs=np.clip(vs+bend,0.,1.)
    res=np.c_[np.interp(vs,mu,src[:,0]),np.interp(vs,mu,src[:,1])]
    stretch=.93+.016*(trial%6)
    res[:,1]=(res[:,1]-src[:,1].mean())*stretch+src[:,1].mean()+(.18 if k==0 else -.18)*np.sin(.71*trial)
    res[:,0]+=.16*np.sin(np.pi*(vs+.33*trial))+.11*(k-.5)*np.cos(np.pi*vs)
    res+=rng.normal(0,amp,res.shape)
    return res
def axes_drop(axis,keep,theta,rot,trial,rng,rr):
    if keep==len(axis):return axis
    if keep>len(axis):return axis
    z=axis[:,:2]@rot;c=np.mean(rr,axis=0)
    # Choose row fronts adjacent to the center band, not arbitrary frozen pockets.
    dist=cKDTree(rr).query(z)[0]+.10*abs(z[:,1])
    dist=dist+rng.uniform(0,.35,len(z))
    ix=[]
    for _ in range(len(axis)-keep):
        best=int(np.argmin(dist));ix.append(best)
        dist[best]=np.inf
        dist+=.35*np.exp(-np.linalg.norm(z-z[best],axis=1)/1.8)
    return np.delete(axis,ix,axis=0)
def candidate_bank(p,L,rng,theta):
    ends=np.arange(8)+(.5-.5*L)
    mirror=-ends
    z=np.r_[np.array([(x,y) for x in ends for y in ends]),np.array([(x,y) for x in mirror for y in mirror]),
            np.array([(x,y) for x in ends for y in mirror]),np.array([(x,y) for x in mirror for y in ends])]
    rnd=rng.uniform(-.5*L+.5,.5*L-.5,(680,2))
    loc=np.r_[z,rnd,*(z+rng.normal(0,.095,z.shape) for _ in range(2))]
    ang=np.r_[np.zeros(len(z)),rng.choice([0.,theta,-theta,.5*theta],len(rnd)),np.zeros(2*len(z))]
    q=np.c_[loc,ang]
    near=cKDTree(p[:,:2]).query(q[:,:2],k=1)[0]
    return q[near>.38]
def extras(p,L,nadd,rng,theta,axis_only=False):
    if not nadd:return np.empty((0,3))
    c=candidate_bank(p,L,rng,theta)
    if axis_only:c=c[abs(c[:,2])<.001]
    q=p.copy();out=[]
    for _ in range(nadd):
        d=pair_gaps(c[:,:2],c[:,2],q[:,:2],q[:,2])
        loss=np.square(np.minimum(d,0.)).sum(axis=1)+rng.uniform(0,.014,len(c))
        g=(abs(np.cos(c[:,2]))+abs(np.sin(c[:,2])))*.5
        loss+=3*np.square(np.maximum(0.,abs(c[:,:2])+g[:,None]-L*.5)).sum(1)
        ix=int(np.argmin(loss));out.append(c[ix])
        q=np.r_[q,c[ix:ix+1]]
        keep=np.linalg.norm(c[:,:2]-c[ix,:2],axis=1)>.45;c=c[keep]
    return np.asarray(out)
def build(p,L,arm,trial):
    rng=np.random.default_rng(884677+trial)
    axis,s0,s1,theta,rot=decompose(p)
    if arm=='direct':
        b=extras(p,L+.02,1,rng,theta)
        q=np.r_[p,b]; cohorts=np.r_[np.zeros(len(p),bool),True]
        q+=rng.normal(0,[.01,.01,.025],q.shape)
        return q,cohorts
    nt=int(arm.replace('ribbon','').replace('recovery',''))
    count=54 if arm.startswith('recovery') else 55
    keep=count-nt
    p0=nt//2 if trial%2==0 else (nt+1)//2
    p1=nt-p0
    z=np.r_[shift_profile(s0,p0,rng,0,.023,trial),shift_profile(s1,p1,rng,1,.023,trial)]
    a=np.full(nt,theta)+rng.normal(0,.06,nt)
    ribbon=np.c_[z@rot.T,a]
    other=axes_drop(axis,keep,theta,rot,trial,rng,z)
    q=np.r_[other,ribbon]
    q=np.r_[q,extras(q,L+.02,max(0,keep-len(other)),rng,theta,axis_only=True)]
    assert len(q)==count
    cohorts=np.arange(count)>=len(other)
    return q,cohorts
def exact(q):
    r,L=repair_fixed_axis(q)
    r2,L2=repair_uniform(q)
    if L is None or (L2 is not None and L2<L):r,L=r2,L2
    parsers=multiroute(r) if L is not None else {}
    cert=max(float(t['side']) for t in parsers.values()) if parsers and all(t['side'] for t in parsers.values()) else None
    return cert,parsers,r
def work(args):
    p,L,arm,trial=args
    q,cohorts=build(p,L,arm,trial);n=len(q)
    stages=[]
    if n==54:
        schedule=((7.92,.87),(7.895,.93),(7.869,.978),(7.851,1.),(7.85,1.))
    else:
        schedule=((8.005,.84),(7.991,.91),(7.975,.965),(7.963,.994),(GATE,1.))
    prev=None
    for i,(W,S) in enumerate(schedule):
        if prev is None:q[:,:2]+=W*.5
        else:q[:,:2]+=(W-prev)*.5
        old=q.copy()
        sizes=np.where(cohorts,S,1.)
        assert np.min(sizes)>=.8
        def fit(z):
            val,G,_=scaled_loss(z,W,sizes)
            return val,G
        res=minimize(fit,q.ravel(),method='L-BFGS-B',jac=True,
                    options={'maxiter':560 if i<4 else 1000,'gtol':3e-10,'ftol':2e-16,'maxls':32})
        q=res.x.reshape(n,3)
        f,_,peak=scaled_loss(res.x,W,sizes)
        stages.append(dict(side=W,cohort_side=S,overlap=f,peak=peak,it=int(res.nit),
                            stage_change=change(old,q)))
        prev=W
    assert min(sizes)==max(sizes)==1.
    cert,parsers,z=exact(q)
    return dict(n=n,arm=arm,trial=trial,cert=cert,parsers=parsers,stages=stages),z
def donor_rows(path):
    # Read exactly the 54 n=54 records. Never advance CSV to an n=55 row.
    points=[]
    with path.open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            n=int(r['n'])
            if n>54:break
            if n!=54:continue
            j=len(points)
            if int(r['square_id'])!=j or int(r['id'])!=54*53//2+j:
                raise ValueError('bad n=54 input row')
            points.append(tuple(r[k] for k in ('x','y','angle')))
            if len(points)==54:return points
    raise ValueError('n=54 donor not found')
def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('baseline',type=Path);pa.add_argument('out',type=Path);pa.add_argument('--trials',type=int,default=10)
    a=pa.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    r54=donor_rows(a.baseline)
    h614=hashlib.sha256('\n'.join(','.join(r) for r in r54).encode()).hexdigest()
    p,L=center(np.array(r54,float))
    save_candidates(a.out/'donor_54.csv',{54:r54})
    report=dict(baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),donor_rows_sha256=h614,donor_v20=list(verify((54,r54))),
                donor_count_only=54,goal_55=GATE,offer_55_must_beat=BLIND_N55,gradient_check=sanity(),
                control=[],runs=[],best={})
    control={}
    def write():
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,q in pool.map(work,[(p,L,'recovery16',t) for t in range(5)]):
            report['control'].append(record); val=record['cert']
            if val is not None and val<control.get('best',99.):
                control['best']=val
                save_rows(a.out/'control_54.csv',q)
        report['control_best']=control
        write()
        print('control',control,flush=True)
        for record,q in pool.map(work,[(p,L,arm,t) for t in range(a.trials) for arm in ARMS]):
            report['runs'].append(record); k=record['arm'];val=record['cert']
            if val is not None and val<report['best'].get(k,99.):
                report['best'][k]=val
                save_rows(a.out/f'best_{k}_55.csv',q)
            print(record['trial'],k,val,record['stages'][-1]['overlap'],flush=True)
            write()
        best=report['best']
        if best and min(best.values())<BLIND_N55-1e-8:
            arm=min(best,key=best.get)
            (a.out/'offer_55.csv').write_bytes((a.out/f'best_{arm}_55.csv').read_bytes())
if __name__=='__main__':main()
