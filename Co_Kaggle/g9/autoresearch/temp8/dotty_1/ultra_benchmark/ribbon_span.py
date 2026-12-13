"""Analytic wall chords determine the span of each empty nine-site ribbon strand."""
import argparse, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.eject_reseat import pair_gaps
from autoresearch.temp8.dotty_1.vacancy_relax import optimize
from autoresearch.temp8.dotty_1.ultra_benchmark.ribbon_growth import scaled_loss,exact,save_rows,center,decompose,BLIND_N55,GATE,donor_rows
PAD=2e-8
def limits(L,a,u):
    c=np.cos(a);s=np.sin(a);B=.5*(L-c+s)
    x0=c*u;y0=s*u
    lo=np.maximum((-B-x0)/(-s),(-B-y0)/c)
    hi=np.minimum((B-x0)/(-s),(B-y0)/c)
    return lo,hi
def min_angle(L,us,counts):
    theta=np.radians(np.linspace(24,44.999,224))
    lo,hi=limits(L,-theta[:,None],np.array(us))
    gaps=np.min(hi-lo-np.array(counts)[None,:]+1,axis=1)
    indices=np.flatnonzero(gaps>=0)
    return float(theta[indices[0]]) if len(indices) else None
def axis_field(L,threshold,trace):
    z=(L-1)*.5-np.arange(7)*(1+PAD)-4e-8
    phase,phase2=trace
    current=[]
    for i,x in enumerate(z):
        for j,y in enumerate(-z):
            x1=x-phase*(j/7.)**2;y1=y+phase2*(i/7.)**2
            if (x+y>=-threshold and x1-y1>=-threshold) or x1-y1>=0.:
                current.append((x1,y1))
    vis=np.array(current)
    return np.c_[np.r_[vis,-vis],np.zeros(2*len(vis))]
def profile(L,nr,gap,phase,skew,trace,open_choice):
    n0=nr//2;n1=nr-n0
    if open_choice%2:n0,n1=n1,n0
    us=(-gap/2.+skew,gap/2.+skew)
    a0=min_angle(L,us,(n0,n1))
    if a0 is None:return None
    t=-min(np.pi/4.,a0+phase)
    R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    uv=[]
    for u,n in zip(us,(n0,n1)):
        lo,hi=limits(L,t,u);frac=[0,.25,.5,.75,1.][open_choice%5]
        start=(1-frac)*lo+frac*(hi-n+1)
        for k in range(n):
            v=start+k
            # Mild zigzag leaves the two sparsely shifted strands room to
            # relax independently while respecting the wall-normal aperture.
            u0=u+np.sin(np.pi*k/(n-1))*skew*.40
            uv.append((u0,v))
    tiles=np.c_[np.array(uv)@R.T,np.full(nr,t)]
    # All four corners considered; the diagonal corners can supply isolated
    # axis tiles if a ribbon end can move inward.
    apex=.5*(L-1)-3e-8
    core=axis_field(L,.14,trace)
    P=np.r_[core,np.array([[apex,apex,0],[-apex,-apex,0]])]
    H=pair_gaps(P[:,:2],P[:,2],tiles[:,:2],tiles[:,2])
    costs=np.square(np.minimum(H,0.)).sum(1)
    qt=tiles.copy();ln=55-nr
    ready=[]
    for k in range(ln):
        i=int(np.argmin(costs));val=costs[i]
        if not np.isfinite(val):return None
        q=P[i].copy()
        h=pair_gaps(P[:,:2],P[:,2],q[None,:2],q[None,2])[:,0]
        ready.append((q,val));costs+=np.square(np.minimum(h,0.));costs[i]=np.inf
    q=np.r_[tiles,np.array([p for p,v in ready])]
    f0,_,_=scaled_loss((q+np.array([L/2,L/2,0])).ravel(),L,np.ones(55))
    return q,nr,float(f0),float(t),int(sum(v<1e-14 for p,v in ready))
def test(case):
    tag,P,L,nt,ds,ang,count,arm=case
    q=P.copy();q[:,:2]+=L*.5;trace=[]
    start=L
    schedule=[(max(L,7.991),.97),(7.981,.99),(7.968,1.),(GATE,1.)] if arm=='ribbon_growth' else [(max(L,7.991),1.),(7.981,1.),(7.968,1.),(GATE,1.)]
    for W,h in schedule:
        q[:,:2]+=.5*(W-start);start=W
        radius=np.r_[np.full(nt,h),np.ones(len(q)-nt)]
        if h==1.:
            q,it,(E,peak)=optimize(q,W,620)
        else:
            def fun(x):return scaled_loss(x,W,radius)[:2]
            zz=minimize(fun,q.ravel(),method='L-BFGS-B',jac=True,
                        options=dict(maxiter=620,gtol=4e-10,ftol=1e-16,maxls=36))
            q,it=zz.x.reshape(-1,3),zz.nit
            E,_,peak=scaled_loss(q.ravel(),W,radius)
        trace.append(dict(side=W,relaxed_tiles_side=h,iterations=int(it),overlap=E,peak=peak))
    val,comp,r=exact(q)
    return dict(tag=tag,L=L,nt=nt,start_overlap=ds,axis_initially_intact=count,theta=ang,arm=arm,
                cert=val,v20=comp,trace=trace),r
def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('baseline',type=Path);pa.add_argument('out',type=Path);a=pa.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    p=np.asarray(donor_rows(a.baseline),float)
    p,L0=center(p);__,s0,s1,a0,_=decompose(p)
    us=np.array([np.median(s0[:,0]),np.median(s1[:,0])]);lo,hi=limits(GATE,a0,us)
    # First certify the analytical chord from known lengths in the diagonal 2×9 case.
    assert min_angle(GATE,[.5,-.5],(9,9))>abs(a0)
    from itertools import product
    db={};count=0
    for nt,L,g,ph,sk,row,ch in product((16,17,18,19),(7.952,7.978,8.008),(1.00001,1.10),
                                     (0,.035,.075),(-.045,0.,.045),((0.,0.),(.08,.14)),range(5)):
        got=profile(L,nt,g,ph,sk,row,ch)
        if got is None:continue
        P,nu,f,an,take=got
        tup=dict(tag=f'{count}-{nt}',L=L,nt=nu,score=f,angle=an,intact=take,gap=g,profile=ph,skew=sk,rowtrace=row,open_choice=ch)
        count+=1
        db.setdefault(nt,[]).append((tup,P))
    jobs=[]
    headers=[]
    for k,pool in db.items():
        cuts=sorted(pool,key=lambda z:(z[0]['score'],-z[0]['intact']))[:9]
        for hd,P in cuts:
            headers.append(hd)
            for arm in ('ribbon_growth','matched_full_unit'):
                jobs.append((hd['tag'],P,hd['L'],k,hd['score'],hd['angle'],hd['intact'],arm))
    report=dict(baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),donor_n=54,
                held_out_gate=GATE,offer_lt=BLIND_N55,
                old_wall_v_sup=hi.tolist(),old_wall_v_inf=lo.tolist(),
                donor_center_spans=(hi-lo).tolist(),exact_unit_nine_requires_center_span=8.,
                minimum_angle_for_2x9=float(min_angle(GATE,[.5,-.5],(9,9))),
                screened=count,stage0=headers,runs=[],best={})
    best={}
    with ProcessPoolExecutor(2,mp_context=get_context('spawn')) as pool:
        for record,q in pool.map(test,jobs):
            k=record['arm'];val=record['cert'];report['runs'].append(record)
            if val is not None and val<best.get(k,99.):
                best[k]=val
                save_rows(a.out/f'{k}_best.csv',q)
            print(record['tag'],k,val,record['axis_initially_intact'],flush=True)
            report['best']=best
            (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
        if best and min(best.values())<BLIND_N55-1e-8:
            arm=min(best,key=best.get)
            (a.out/'offer_55.csv').write_bytes((a.out/f'{arm}_best.csv').read_bytes())
if __name__=='__main__':main()
