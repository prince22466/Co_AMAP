"""n190: exact piecewise-linear marginal load schedules and permutation lift."""
import argparse, csv, hashlib, json, math, os, subprocess, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from autoresearch.common.geometry import bounds, save_candidates
from autoresearch.temp8.dotty_1.target318.seam_growth import four_paths
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import scaled_loss
TARGET=190
WIDTHS=(13.999999,13.992)
TRIALS=6
CAP_FIT=320
PERM_STEPS=150000
CHORD_GATE=.012
PAIR_PEAK_GATE=.20
PAIR_SQ_GATE=.30
def chords(theta):
    co=np.cos(np.abs(theta));si=np.sin(np.abs(theta))
    assert np.min(si)>0
    return .5*(co+si),.5*(co-si),si,1/(co*si)
def shape_data(theta):
    h,d,s,k=chords(theta)
    knots=np.c_[-h,-d,d,h].ravel()
    owner=np.repeat(np.arange(len(theta)),4)
    return (h,s,k,knots,owner)
def profiles(x,model):
    h,s,k,knots,owner=model
    v=(x[owner]+knots)[:,None]-x[None,:]
    r=h-abs(v)
    y=np.clip(r,0.,s)*k
    g=np.where((r>0.)&(r<s),-np.sign(v)*k,0.)
    return y.sum(axis=1),g
def objective(x,model,L,goal=None,weight=0.):
    y,g=profiles(x,model)
    active=(y>=L)
    r=np.where(active,y-L,0.)
    der=-r@g+np.bincount(model[-1],weights=r*g.sum(axis=1),minlength=len(x))
    return .5*(r@r)+.5*weight*np.sum((x-goal)**2),der+weight*(x-goal)
def max_chord(data):
    q=np.asarray(data);return [float(profiles(q[:,i],shape_data(q[:,2]))[0].max())for i in (0,1)]
def fit_1d(x,theta,W):
    model=shape_data(theta)
    h=model[0]
    x=np.clip(x,h+1e-7,W-h-1e-7)
    cur=x.copy()
    trace=[]
    for softness,tie,it in ((0.025,.004,125),(.006,.0009,195)):
        calls=0
        def f(z):
            nonlocal calls
            calls+=1
            return objective(z,model,W-softness,x,tie)
        r=minimize(f,cur,jac=True,method='L-BFGS-B',bounds=list(zip(h+1e-7,W-h-1e-7,strict=True)),
                    options={'maxiter':it,'maxfun':2*it,'maxls':32,'gtol':3e-8,'ftol':2e-13})
        m=float(profiles(r.x,model)[0].max());old=float(profiles(cur,model)[0].max())
        if m<=old+1e-9:cur=r.x
        trace.append(dict(calls=calls,iter=int(r.nit),peak=m,selected=m<=old+1e-9,fun=float(r.fun)))
    return cur,trace
def seed(tr,W):
    rng=np.random.default_rng(5915527+4327*tr)
    coord=np.array([(i,j)for i in range(14)for j in range(14)],float)
    # Independent random deletion control; not a vacancy-network model.
    dropped=rng.choice(196,6,replace=False)
    coord=np.delete(coord,dropped,axis=0)
    x,y=coord.T-6.5
    noise=rng.uniform(-.1,.1,len(x))
    if tr%3==0:
        pattern=np.minimum(abs(.76*x-y),abs(.76*x+y))+.12*(abs(x)+abs(y))+noise
        ns=[76,26];magnitudes=[.014,.378,.555]
    elif tr%3==1:
        pattern=np.minimum(abs(x+.4*y),abs(y-.4*x))+.18*(abs(x)+abs(y))+noise
        ns=[72,18];magnitudes=[.011,.419,.592]
    else:
        pattern=np.abs(np.hypot(x,y)-4.5)+.2*np.minimum(abs(x),abs(y))+noise
        ns=[68,20];magnitudes=[.019,.395,.634]
    order=np.argsort(pattern)
    g=np.zeros(TARGET,dtype=int);g[order[:ns[0]]]=1;g[order[ns[0]:sum(ns)]]=2
    th=np.asarray(magnitudes)[g]*np.where((x+.1)*(y-.1)<0.,-1.,1.)
    Q=np.c_[coord*(W-1)/13+.5,th]
    Q[:,:2]+= rng.uniform(-.09,.09,size=(TARGET,2))
    h=chords(th)[0][:,None]
    Q[:,:2]=np.clip(Q[:,:2],h+1e-7,W-h-1e-7)
    return Q,g,dropped
def job(data):
    ix,tr,W=data
    p,g,d=seed(tr,W)
    q=p.copy()
    trace=[]
    for k in (0,1):
        q[:,k],onex=fit_1d(p[:,k],p[:,2],W);trace.append(onex)
    return p,q,g,dict(width=W,index=ix,seed=tr,trace=trace,removed=d.tolist(),proc_pre=max_chord(p),proc_post=max_chord(q))
def sat(q):
    pairs=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=pairs.T
    z=q[j,:2]-q[i,:2];a,b=q[i,2],q[j,2]
    h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    def pg(t):
        c,s=np.cos(t),np.sin(t)
        return np.maximum(abs(c*z[:,0]+s*z[:,1]),abs(c*z[:,1]-s*z[:,0]))
    v=np.maximum(0.,h-np.maximum(pg(a),pg(b)))
    return dict(sq=float(v@v),peak=float(np.max(v,initial=0.)),collisions=int(np.sum(v>1e-8)))
def postfit(z,W,budget):
    u=np.ones(len(z));calls=0
    def f(t):
        nonlocal calls
        calls+=1
        e,g,p=scaled_loss(t,W,u);return e,g
    r=minimize(f,z.ravel(),jac=True,method='L-BFGS-B',
        options=dict(maxiter=budget,maxfun=2*budget,gtol=4e-10,ftol=1e-17,maxls=38))
    q=r.x.reshape(-1,3)
    return q,dict(calls=calls,nit=int(r.nit),energy=float(r.fun),after=sat(q))
def saved(q,out,name,W):
    z=q.copy();z[:,:2]-=.5*W
    for eps in (0.,5e-8,2e-7,8e-7,3e-6):
        w=z.copy();w[:,:2]*=1+eps;rows=[[format(y,'.17g') for y in x]for x in w]
        v=four_paths(rows)
        if all(r['side']for r in v.values()):
            f=out/f'{name}.csv';save_candidates(f,{len(z):rows})
            return dict(csv=f.name,side=max(float(r['side'])for r in v.values()),routes=v,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),center_scale=eps)
    return dict(side=None,routes=v)
def sanity():
    rng=np.random.default_rng(141131);th=rng.uniform(.09,.7,score_n:=12);x=np.sort(rng.uniform(.65,3.55,score_n));p=shape_data(th)
    d=.5*rng.normal(size=len(x));L=3.4
    a,g=objective(x,p,L,x,.001)
    h=1e-7;err=abs((objective(x+h*d,p,L,x,.001)[0]-objective(x-h*d,p,L,x,.001)[0])/(2*h)-g@d)
    assert err<8e-7
    # True right/left endpoint maxima must dominate every sampled square chord.
    grid=np.linspace(0,4.2,10001);H,s,k,_,_=p
    sample=np.sum(np.clip(H-abs(grid[:,None]-x[None,:]),0.,s)*k,axis=1)
    exact=float(np.max(profiles(x,p)[0]));assert exact>=sample.max()-1e-10
    return dict(fd_error=float(err),sweep_max=float(sample.max()),knot_max=exact)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);z=a.parse_args();D=z.out.resolve();D.mkdir(parents=True,exist_ok=True)
    spec=dict(target=190,widths=WIDTHS,min_chord_gate_excess=CHORD_GATE,max_pair_overlap=PAIR_PEAK_GATE,
       max_pair_square_sum=PAIR_SQ_GATE,perm_steps=PERM_STEPS,caps_1d=CAP_FIT,target_coordinates_opened=False,source_use='no layout/donor poses')
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    cases=[(ix,k,W) for ix,(W,k) in enumerate((w,k) for w in WIDTHS for k in range(TRIALS))]
    with ProcessPoolExecutor(max_workers=2) as pool:
        R=list(pool.map(job,cases))
    out=[s for p,q,g,s in R]
    (D/'marginal_only.json').write_text(json.dumps(out,indent=2)+'\n')
    print('1D gate',sum(max(d['proc_post'])<=d['width']+CHORD_GATE for d in out),'/',len(out),flush=True)
    with tempfile.TemporaryDirectory() as bt:
        B=Path(bt);cpp=Path(__file__).with_name('permutation.cpp')
        subprocess.run(['g++','-O3','-march=native','-fopenmp',str(cpp),'-o',str(B/'p')],check=True)
        s=[str(2*len(R))]
        for p,q,g,d in R:
            for arm,Q in enumerate((p,q)):
                s.append(f"{d['index']} {arm} {len(Q)} {PERM_STEPS} {d['width']}")
                s.extend(' '.join(str(v)for v in [*a,int(j)])for a,j in zip(Q,g,strict=True))
        (B/'in').write_text('\n'.join(s)+'\n')
        subprocess.run([str(B/'p'),str(B/'in'),str(B/'out')],check=True)
        raw=(B/'out').read_text()
    it=iter(raw.splitlines());results=[];Z=[]
    for p,q,g,r in R:
        for arm,Q in enumerate((p,q)):
            li=next(it).split();ix,i,n,budget,moves=map(int,li[:5]);assert ix==r['index'] and i==arm and n==TARGET and budget==PERM_STEPS
            q=np.asarray([list(map(float,next(it).split()))for _ in range(n)])
            assert np.array_equal(q[:,3],g) and np.array_equal(abs(q[:,2]),abs(Q[:,2]))
            for k in (0,1):
                for i in np.unique(g):
                    assert np.array_equal(np.sort(q[g==i,k]),np.sort(Q[g==i,k]))
            q=q[:,:3].copy(); S=sat(q);initial=sat(Q)
            assert abs(float(li[8])-S['sq'])<1e-8 and abs(float(li[5])-initial['sq'])<1e-8
            cm=max_chord(q); assert max(abs(np.asarray(cm)-np.asarray(max_chord(Q))))<1e-10
            passed=max(cm)<=r['width']+CHORD_GATE and S['peak']<=PAIR_PEAK_GATE and S['sq']<=PAIR_SQ_GATE
            Z.append(q)
            results.append(dict(trial=ix,seed=r['seed'],arm=('stratified' if arm==0 else 'marginal'),width=r['width'],
               before=initial,after=S,chords=cm,accepted_moves=moves,pass_gate=passed))
    assert next(it,None) is None
    d=dict(spec=spec,sanity=sanity(),preflight=out,runs=results,postfit=[],
           permutation_raw_sha256=hashlib.sha256(raw.encode()).hexdigest())
    (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
    print('permutation gate',sum(x['pass_gate']for x in results),'/',len(results),flush=True)
    # Matched fit only for the best gated marginal seed per width, plus exact same-budget control.
    for W in WIDTHS:
        C=[i for i,x in enumerate(results) if x['width']==W and x['arm']=='marginal' and x['pass_gate']]
        if not C: continue
        i=min(C,key=lambda j:results[j]['after']['sq'])
        for j in (i,i-1):
            q,meta=postfit(Z[j],W,1650)
            meta.update(trial=results[j]['trial'],width=W,arm=results[j]['arm'],
               witness=saved(q,D,f"n190_{results[j]['trial']}_{results[j]['arm']}",W))
            d['postfit'].append(meta)
            (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
