"""Sealed n52: analytic mixed crystals → stress-triggered mirror clusters → free polish."""
import argparse, csv, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps,pressures
from autoresearch.temp8.dotty_1.vacancy_relax import residual,optimize
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.connected import change
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,exact,save_rows
REF=7.70710678119
GRID=8.
GATE=GRID-.90*(GRID-REF)
N=52
NTRIAL=8
SIZES=[6,10,14,18,22,26]
SHAPES=((5,5,4,4,.204),(6,4,5,3,.145),(6,5,5,4,.163),(5,5,4,4,.225),
        (6,4,5,3,.131),(5,5,4,4,.174),(6,5,5,4,.142),(5,5,4,4,.212))
def make(t):
    w,h,k,l,ang=SHAPES[t]
    p0=np.array([(i,j)for i in range(8)for j in range(8)if i>=w or j>=h])
    n=len(p0)+k*l-N
    cro=[(w+x%(8-w),h+x%(8-h))for x in range(n)]
    # Spread the three deletions over distinct row/column crossings when possible.
    if len(set(cro))<n:raise RuntimeError('invalid axis vacancies')
    axial=np.array([(i+.5,j+.5,0.)for i,j in p0 if (i,j)not in cro],float)
    b=np.array([(i-(k-1)/2,j-(l-1)/2) for i in range(k) for j in range(l)],float)
    r=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    dim=np.array([k*abs(r[0,0])+l*abs(r[0,1]),k*abs(r[1,0])+l*abs(r[1,1])])
    free=np.array([w,h])-dim
    assert np.min(free)>0, (t,dim)
    bias=np.array([(-1)**t,(-1)**(t//2)])*.27*free
    z=b@r.T+np.array([w/2,h/2])+bias
    q=np.r_[axial,np.c_[z,np.full(len(z),ang)]]
    q[:,:2]*=(1+1.5e-7)
    L=8.*(1+1.5e-7)
    for _ in range(t%4):
        q[:,:2]=np.c_[L-q[:,1],q[:,0]];q[:,2]+=np.pi/2
    if t%2:q[:,0]=L-q[:,0];q[:,2]=np.pi-q[:,2]
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    q,_=center(q)
    q[:,:2]+=.5*L
    assert len(q)==N
    v=multiroute(q)
    assert all(c['side'] is not None for c in v.values()),(t,v)
    return q,L,v
def hot_reflector(p,L,t,rng):
    pressure=pressures(p,L)
    w=(pressure+1e-5)**.70
    i=int(rng.choice(len(p),p=w/w.sum()))
    xy=p[:,:2];a=p[:,2]
    g=pair_gaps(xy[i],a[i],xy,a).ravel()
    g[i]=1.
    j=int(np.argmin(g));out=(xy[i]-xy[j]);out/=np.linalg.norm(out)
    angle=np.arctan2(out[1],out[0])+rng.uniform(-.51,.51)
    normal=np.array([np.cos(angle),np.sin(angle)])
    if t%3==2:
        # Alternative reflection orientations through the stress-hot region,
        # not sampled global tile angles.
        angle+=np.pi/2
        normal=np.array([np.cos(angle),np.sin(angle)])
    step=rng.uniform(.28,.92)
    support=(abs(np.cos(p[i,2]))+abs(np.sin(p[i,2])))/2
    for _ in range(2):
        test=xy[i]+step*normal
        if min(np.minimum(test,L-test))>=support+.08:break
        normal=-normal;angle+=np.pi
        step*=.87
    d=xy[i]@normal+.5*step
    q=p.copy()
    q[:,:2]-=2.*(q[:,:2]@normal-d)[:,None]*normal
    q[:,2]=(2*angle+np.pi-q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return i,q,normal,d
def recruit(p,q,i,K):
    old=pair_gaps(p[:,:2],p[:,2],p[:,:2],p[:,2])
    new=pair_gaps(q[:,:2],q[:,2],p[:,:2],p[:,2])
    m=len(p);ids=np.arange(m)
    diag=np.eye(m,dtype=bool)
    # Recruitment rewards new cross-boundary overlap of a prospective reflected
    # square with an unchanged neighbor. The reflected cluster keeps internal
    # distances/angles by isometry, avoiding those cross-interface penalties.
    benefit=np.maximum(0.,-new)-.72*np.maximum(0.,-old)
    benefit+=.028*np.maximum(0.,.26-new)
    benefit[diag]=0.
    W=np.array([i])
    hot=benefit[i].copy()
    while len(W)<K:
        val=hot.copy()
        val[W]=-np.inf
        val+=.0002*np.exp(-np.linalg.norm(p[:,:2]-p[i,:2],axis=1))
        j=int(np.argmax(val))
        W=np.r_[W,j]
        hot=np.maximum(hot,benefit[j])
    close=np.argsort(np.linalg.norm(p[:,:2]-p[i,:2],axis=1),kind='stable')[:K]
    return W,close
def mirror(p,q,w,L):
    r=p.copy();r[w]=q[w].copy()
    a=r[w,2];h=.5*(abs(np.cos(a))+abs(np.sin(a)))
    # An outlying reflected block is translated collectively just enough to
    # restore soft proximity to the box, preserving its internal distances.
    lo=(h[:,None]-r[w,:2]).max(0);hi=(L-h[:,None]-r[w,:2]).min(0)
    d=np.where(lo<hi,np.clip(0.,lo,hi),.5*(lo+hi))
    r[w,:2]+=d
    return r
def shape_check():
    P,_,_=make(0)
    rng=np.random.default_rng(945)
    i,Q,n,d=hot_reflector(P,7.99,0,rng)
    G0=pair_gaps(P[:,:2],P[:,2],P[:,:2],P[:,2])
    G1=pair_gaps(Q[:,:2],Q[:,2],Q[:,:2],Q[:,2])
    err=float(np.max(abs(G0-G1)))
    assert err<1e-11
    return err
def relax(q,L0):
    q=q.copy();trace=[]
    for z,it in zip((7.865,7.805,GATE),(340,500,680),strict=True):
        q[:,:2]+=.5*(z-L0)
        q,t,(loss,peak)=optimize(q,z,it)
        trace.append(dict(side=z,it=t,overlap=loss,peak=peak))
        L0=z
    a,b,p=exact(q)
    return dict(cert=a,parsers=b,trace=trace),p
def trial(t):
    p,L,v=make(t);box=7.915
    r=p.copy();r[:,:2]+=.5*(box-L)
    r,_,(e,peak)=optimize(r,box,480)
    result={'trial':t,'source':v,'warm_overlap':e,'warm_peak':peak,'arms':[]}
    wr={}
    D,p1=relax(r,box)
    D.update(arm='direct')
    result['arms'].append(D);wr['direct']=(D['cert'],p1.copy())
    for k,K in enumerate(SIZES):
        rng=np.random.default_rng(713850+311*t+883*k)
        i,Q,normal,d=hot_reflector(r,box,k,rng)
        A,B=recruit(r,Q,i,K)
        for name,W in [('stress_cluster',A),('nearest',B)]:
            seed=mirror(r,Q,W,box)
            pre=residual(seed.ravel(),box)[::2]
            rec,out=relax(seed,box)
            rec.update(arm=name,k=k,K=K,root=i,group=list(map(int,W)),mirror_normal=normal.tolist(),line_offset=float(d),
                       raw_overlap=float(pre[0]),raw_peak=float(pre[1]),initial_changed=change(r,seed),
                       finished_changed=change(r,out))
            best=wr.get(name,(99.,None))
            if rec['cert'] is not None and rec['cert']<best[0]:wr[name]=(rec['cert'],out.copy())
            result['arms'].append(rec)
    return result,wr
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(n=N,grid=GRID,sealed_scalar=REF,gate=GATE,archive_coordinates=False,starts=NTRIAL,matched_cut_sizes=SIZES,
               layout_family='legal analytic tilted matrix and independently constructed axis banks; no archival geometry',
               gate_to_continue='exact full n52 gate and no incumbent refinement before pass')
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    report=dict(configuration=spec,isometry_control=shape_check(),runs=[],best={})
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,candidates in pool.map(trial,range(NTRIAL)):
            report['runs'].append(record)
            print(record['trial'],{k:v[0]for k,v in candidates.items()},flush=True)
            for k,(L,p) in candidates.items():
                if L is not None and L<report['best'].get(k,99.):
                    report['best'][k]=L
                    save_rows(o/f'{k}_best.csv',p)
            (o/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    wins=[(L,k)for k,L in report['best'].items()if L<REF-1e-8]
    if wins:
        L,k=min(wins);(o/'offer_52.csv').write_bytes((o/f'{k}_best.csv').read_bytes())
if __name__=='__main__':main()
