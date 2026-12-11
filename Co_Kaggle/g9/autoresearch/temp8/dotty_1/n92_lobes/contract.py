"""Contract newly exact zero-core n91 layouts without admitting core recurrence."""
import argparse, csv, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact
from autoresearch.temp8.dotty_1.n92_collective.collective import center,shear,participation,contact,N,ONE,ZERO
from autoresearch.temp8.dotty_1.n92_lobes.lobes import locks,h,pressure,choose_disjoint,chord_profile,GOAL
SOURCES=('seed0_1_reversed_release_topology_91.csv','seed0_0_reversed_release_topology_91.csv')
STEP=(.012,.020,.013,.028,.022,.035,.013,.042,.016,.028)
STAGE=(375,625,850)
MARGIN=.00012
PATIENCE=4
def cut_pool(P,pad,old,cap):
    r=locks(P,pad)
    if not r:return []
    H=h(P);covered=set(old)
    out=[]
    for a,S in sorted(r,key=lambda k:(-r[k],k)):
        if any(u==a and i in S and j in S for u,i,j in covered):continue
        X=P[list(S),a];D=H[list(S)]
        cost=(D[:,None]+D[None,:])-(X[:,None]-X[None,:])
        np.fill_diagonal(cost,np.inf)
        i,j=np.unravel_index(cost.argmin(),cost.shape)
        K=(a,S[i],S[j]);out.append(K);covered.add(K)
        if len(out)==cap:break
    return out
def one(P,goal,arm):
    q=P.copy()
    C=cut_pool(q,.04,[],14)if arm else []
    T=[]
    for k,(nit,power)in enumerate(zip(STAGE,(2.,4.,6.),strict=True)):
        if arm and k>0:C.extend(cut_pool(q,.025,C,8))
        cp=C.copy()
        def f(X):
            p=X.reshape((N,3))
            return pressure(p,cp,goal,power)[:2]
        def fun(X):
            u,v=f(X);return u,v.ravel()
        A=minimize(fun,q.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=nit,maxls=38,ftol=1e-18,gtol=4e-10))
        q=center(A.x.reshape((N,3)))
        u,v,w=shear.value(q,ONE,ZERO,goal)
        rr=dict(stage=k,fit_iter=int(A.nit),native_energy=u,native_peak=w,cut_count=len(C),actual_cores=len(locks(q)))
        z=shear.try_repair(q)
        if z is None:T.append((rr,None,None));continue
        L,b,Lv,how=z
        rr.update(draft_repaired_side=L,legal_repair=how)
        T.append((rr,b,Lv))
    return T
def worker(args):
    i,P,L=args
    trace=[]
    stagnant=0
    S=P.copy()
    for k,d in enumerate(STEP):
        target=max(GOAL,L-d)
        R=[]
        for a in (False,True):
            x=one(P,target,a)
            # Save the narrowest sampled physical state plus the best
            # zero-core state if distinct. Each is exact verified in parent.
            z=[]
            for tag,want in [('width',False),('topology',True)]:
                ok=[(r,p,v)for r,p,v in x if p is not None and (not want or not locks(p))]
                if not ok:continue
                q,b,v=min(ok,key=lambda e:e[0]['draft_repaired_side'])
                if any(np.array_equal(b,U[2])for U in z):continue
                z.append((tag,q,b,v))
            R.append((a,z,[r for r,p,v in x]))
        accepts=[]
        for a,z,T in R:
            for tag,r,p,v in z:
                if locks(p):continue
                raw=[tuple(format(x,'.17g') for x in z)for z in p]
                check=routes(N,raw)
                if not all(q['side']for q in check.values()):continue
                side=max(float(q['side'])for q in check.values())
                if side<L-MARGIN:accepts.append((side,a,tag,p))
        d=dict(source=i,step=k,starting_side=L,attempted_width=target,arms=R)
        d['success']=None
        if accepts:
            L,a,t,Q=min(accepts,key=lambda z:z[0]);P=center(Q)
            d['success']=dict(side=L,arm=('core_guard'if a else 'unconstrained'),selection=t,movement=participation(S,P))
            stagnant=0
        else:stagnant+=1
        trace.append(d)
        if L<10. or stagnant>=PATIENCE:break
    return trace
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source_root',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(sources=SOURCES,n=N,strict=10.,test=GOAL,steps=STEP,persistence=PATIENCE,fit_iterations_per_attempt=STAGE,accept_width=MARGIN,
          accepted_only_if_four_route_valid_and_zero_cores=True,comparison='same actual zero-core start every paired attempt',cores=2)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    shear.native(D)
    P=[];refs=[]
    for i,path in enumerate(SOURCES):
        [(n,raw)]=list(groups(z.source_root/path));assert n==N
        R=routes(n,raw);assert all(x['side']for x in R.values())
        p=center(np.asarray(raw,float));assert len(locks(p))==0
        L=max(float(x['side'])for x in R.values())
        refs.append(dict(path=path,side=L,loads=chord_profile(p)));P.append((i,p,L))
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(worker,P))
    d=dict(spec=spec,sources=refs,runs=[])
    for run in R:
        rx=[]
        for r in run:
            a=[]
            for mode,z,t in r.pop('arms'):
                name='core_guard'if mode else 'unconstrained'
                saved=[]
                for tag,rec,p,v in z:
                    cert=exact(p,v,D,f'seed{r["source"]}_{r["step"]}_{name}_{tag}')
                    saved.append(dict(selection=tag,mode=name,stage=rec['stage'],witness=cert,tenfold_cores=len(locks(p)),
                                      full_chord_peaks=chord_profile(p),target_gain=bool(cert['side'] is not None and cert['side']<10.)))
                a.append(dict(arm=name,stages=t,saved=saved))
            rx.append(r|{'arms':a})
        d['runs'].append(rx)
    (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
