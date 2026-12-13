"""Sealed n66 reverse deletion from synthetic multi-room parents."""
import argparse, csv, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps, pressures
from autoresearch.temp8.dotty_1.vacancy_relax import residual,optimize
from autoresearch.temp8.dotty_1.ultra_benchmark.disjunctive import multiroute
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import center,exact,save_rows
from autoresearch.temp8.dotty_1.ultra_benchmark.connected import change
N=66
REF=8.65685424949
GRID=9.
GATE=GRID-.90*(GRID-REF)
NTRIAL=8
NCUT=4
SCHEDULE=(8.955,8.885,8.805,8.740,GATE)
CAPS=(300,450,550,650,800)
# x, y, width, height; rotated matrix dimensions k,l; k==0 is an isolated pinwheel.
ROOMS=(
  ((1,1,4,4,3,3,.243),(6,5,3,3,0,0,0.)),
  ((0,0,4,3,3,2,.245),(5,6,4,3,3,2,-.261)),
  ((0,0,5,4,4,3,.218),(6,6,3,3,0,0,0.)),
  ((0,0,3,3,0,0,0.),(3,3,3,3,0,0,0.),(6,6,3,3,0,0,0.)),
)
def make(t):
    rooms=ROOMS[t%4]
    pts=[];disallowed=set()
    for c,(x,y,w,h,k,l,a) in enumerate(rooms):
        cells={(i,j)for i in range(x,x+w)for j in range(y,y+h)}
        assert not(disallowed&cells);disallowed|=cells
        dr=.06*np.array([1 if (t+c)%2 else -1,1 if ((t//2)+c)%2 else -1])
        org=np.array([x+w*.5,y+h*.5])+dr
        if not k:
            D=(.5+np.sqrt(.125))*(1+4e-7)
            pts.extend([(*((i*D,j*D)+org),0.)for i in (-1,1)for j in (-1,1)])
            pts.append((*org,np.pi/4))
        else:
            rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            centerline=np.array([(i-(k-1)/2,j-(l-1)/2)for i in range(k)for j in range(l)])@rot.T
            pts.extend([(*p,a)for p in centerline+org])
    pts += [(i+.5,j+.5,0.)for i in range(9)for j in range(9)if(i,j)not in disallowed]
    p=np.asarray(pts)
    p[:,:2]*=1+1.7e-7;L=9*(1+1.7e-7)
    for _ in range((t+1)%4):
        p[:,:2]=np.c_[L-p[:,1],p[:,0]];p[:,2]+=np.pi/2
    if t%2:p[:,0]=L-p[:,0];p[:,2]=np.pi-p[:,2]
    p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    q=multiroute(p)
    assert len(p)>N and all(r['side'] for r in q.values()),(t,q)
    return p,L,q
def chord(p,L,d):
    samples=np.linspace(.05,L-.05,180)
    o=1-d
    a=p[:,2]
    vec0=np.c_[np.cos(a),np.sin(a)]
    vec1=np.c_[-np.sin(a),np.cos(a)]
    lo=np.full((len(samples),len(p)),-np.inf)
    hi=np.full_like(lo,np.inf)
    delta=samples[:,None]-p[None,:,o]
    for v in (vec0,vec1):
        m=np.abs(v[:,d])>1e-14
        z=-v[:,o]*delta
        with np.errstate(divide='ignore',invalid='ignore'):
            b=(z+.5)/np.where(m,v[:,d],1.)
            c=(z-.5)/np.where(m,v[:,d],1.)
        ll=np.where(m,np.minimum(b,c),np.where(np.abs(z)<.5,-np.inf,np.inf))
        hh=np.where(m,np.maximum(b,c),np.where(np.abs(z)<.5,np.inf,-np.inf))
        lo=np.maximum(lo,ll);hi=np.minimum(hi,hh)
    return np.maximum(0.,hi-lo)
def diag(p,L):
    C=np.r_[chord(p,L,0),chord(p,L,1)]
    s=C.sum(1)
    assert s.max()<L+1.e-6
    xy=p[:,:2];a=p[:,2]
    q=p.copy()
    q[:,:2]=(q[:,:2]-.5*L)*(GATE/L)+.5*GATE
    v=pair_gaps(q[:,:2],q[:,2],q[:,:2],q[:,2])
    E=np.square(np.maximum(0.,-v));np.fill_diagonal(E,0.)
    A=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=2)<1.620
    np.fill_diagonal(A,False)
    w=pressures(q,GATE)
    return dict(C=C,excess=s-GATE,E=E,A=A,point=w)
def delete(d,t,k):
    n=len(d['point'])
    sw=np.maximum(0.,d['excess'])
    raw=d['C'].T@sw
    raw/=max(1e-16,raw.max())
    load=d['point'].copy()
    load/=max(1e-16,load.max())
    mass=raw+.82*load+.06
    rng=np.random.default_rng(815002+17329*t+2399*k)
    root=int(rng.choice(n,p=mass/mass.sum()))
    cut=[]
    for arm in ('network','random'):
        ids=[root];extra=d['excess'].copy();extra-=d['C'][:,root]
        E=d["E"].copy();E[root,:]=0.;E[:,root]=0.
        while len(ids)<n-N:
            border=np.where(d['A'][ids].any(0))[0]
            border=border[~np.isin(border,ids)]
            if not len(border):raise RuntimeError('Disjoint local grid')
            if arm=='random':
                j=int(rng.choice(border))
            else:
                gain=np.mean(np.square(np.maximum(0.,extra))[:,None]-
                   np.square(np.maximum(0.,extra[:,None]-d['C'][:,border])),axis=0)
                v=(gain/max(1e-10,gain.max()))+.35*E.sum(0)[border]/max(1e-10,E.sum(0).max())
                v+=rng.uniform(0,.12,len(v))
                j=int(border[np.argmax(v)])
            ids.append(j);extra-=d['C'][:,j]
            E[j,:]=0.;E[:,j]=0.
        remain=np.ones(n,dtype=bool);remain[ids]=False
        cut.append((arm,ids,dict(load_rms=float(np.mean(np.maximum(0.,extra)**2)**.5),
                                 overload_chords=int((extra>1e-10).sum()),raw_contact_overlap=float(E.sum()/2),
                                 root=root)))
    return cut
def minimize_seed(p,L):
    q=p.copy()
    # The unmodified parent with a deleted motif is feasible; each loss-based
    # intermediate is merely a proposal. Track the best independently repaired
    # and three-parser verified witness, never carrying overlap as feasibility.
    V=multiroute(q)
    score=max(float(v['side'])for v in V.values()) if all(v['side'] for v in V.values()) else None
    if score is None:raise RuntimeError('A parent deletion cannot introduce overlap')
    best=(score,q.copy(),V)
    trace=[]
    for goal,cap in zip(SCHEDULE,CAPS,strict=True):
        q[:,:2]+=.5*(goal-L)
        q,nit,(f,peak)=optimize(q,goal,cap)
        cert,v,pfix=exact(q)
        trace.append(dict(goal=goal,nit=nit,overlap=f,peak=peak,certificate=cert))
        if cert is not None and cert<best[0]:best=(cert,pfix.copy(),v)
        L=goal
    return dict(best=best[0],exact=best[2],trace=trace),best[1]
def trial(t):
    p,L,v=make(t);d=diag(p,L)
    record=dict(t=t,num_parent=len(p),parent=v,parent_overload_chords=int((d['excess']>0).sum()),runs=[])
    best={}
    for k in range(NCUT):
        for arm,w,x in delete(d,t,k):
            q=np.delete(p,w,axis=0)
            r,out=minimize_seed(q,L)
            r.update(arm=arm,k=k,removed=w,prediction=x,geometry=change(q,out))
            record['runs'].append(r)
            if r['best']<best.get(arm,(99.,None))[0]:best[arm]=(r['best'],out.copy())
    return record,best
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out.resolve();o.mkdir(parents=True,exist_ok=True)
    spec=dict(n=N,grid=GRID,sealed_scalar=REF,goal=GATE,archive_coordinates=False,matrices='independent staggered chambers',
               trials=NTRIAL,cuts_per_trial=NCUT,schedule=SCHEDULE,iteration_caps=CAPS,
               scope='no follow-on unless the sealed real recovery gate passes')
    (o/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    report=dict(configuration=spec,runs=[],best={})
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,candidates in pool.map(trial,range(NTRIAL)):
            report['runs'].append(record)
            print(record['t'],{k:v[0]for k,v in candidates.items()},flush=True)
            for k,(L,p) in candidates.items():
                if L<report['best'].get(k,99.):
                    report['best'][k]=L
                    save_rows(o/f'{k}_best.csv',p)
            (o/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    wins=[(L,k)for k,L in report['best'].items()if L<REF-1e-8]
    if wins:
        L,k=min(wins);(o/'offer_66.csv').write_bytes((o/f'{k}_best.csv').read_bytes())
if __name__=='__main__':main()
