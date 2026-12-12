"""Balanced two-cavity full-unit growth from the independent owned n89 crystal."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import groups
from .shear import (BASE,V20,L,native,test_gradient,center,find,field,
                                        regular_contact,value,try_repair,validate)
from ..contact_slope import normalize,solve as slope

def solve_pair(P,sites,L,mode,j):
    C=np.array([p for z,p in sites]);alpha=np.array([z for z,p in sites])-.013
    Q=np.r_[P,C];cc=Q.copy()
    K1=field(P,C[0],mode,2*j);K2=field(P,C[1],mode,2*j+1)
    K0=(K1[:-1]+K2[:-1]);K0/=max(1.,np.max(abs(K0)))
    k0=np.r_[K0,np.zeros(2)];s=np.ones(len(Q))
    edges=regular_contact(P)
    trace=[]
    phases=((0,0,0,200),(.27,.12,.10,290),(.40,.28,.19,340),
            (.57,.47,.23,400),(.74,.67,.16,510),(.88,.81,.08,570),
            (1,1,0,700),(1,1,0,1000),(1,1,0,1200))
    for k,(a,b,amp,it) in enumerate(phases):
        z=np.array([a,b])
        if j%2:z=z[::-1]
        s[-2:]=alpha+(1-alpha)*z
        shear=np.ascontiguousarray(amp*k0)
        anchor=(.10,.09,.07,.044,.024,.01,.004,0.,0.)[k]
        def fun(z):
            p=z.reshape(-1,3)
            f,g,_=value(p,s,shear,L)
            q=p[-2:,:2]-C[:,:2]
            if anchor:
                f+=anchor*np.sum(q*q);g[-2:,:2]+=2*anchor*q
            return f,g.ravel()
        R=minimize(fun,cc.ravel(),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=it,ftol=1e-19,gtol=4e-10,maxls=40,maxcor=14))
        cc=R.x.reshape(-1,3)
        f,_,p=value(cc,s,shear,L);E=regular_contact(cc[:-2])
        trace.append(dict(step=k,phase=[float(x) for x in s[-2:]],max_shear=float(abs(shear).max()),
                          energy=f,peak=p,new=len(E-edges),lost=len(edges-E),iterations=int(R.nit)))
    assert np.all(s==1.) and np.all(shear==0.)
    return cc,trace

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True);native(out)
    b=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:center(np.array(r,float)) for n,r in groups(b) if n in (88,89,90)}
    P=D[89]
    R=dict(official=V20,baseline=BASE,grad_error=test_gradient(),width=L,source=89,rows=[],legal_compress=[])
    Q=json.loads((args.primary/'report.json').read_text())
    for arm,j in Q['best'].items():
        W=center(np.array(list(groups(args.primary/j['file']))[0][1],float))
        p,l=normalize(W);r,w,k=slope(p,l,True,28)
        a0=try_repair(r)
        if a0 is not None:
            v,q,g,s=a0
            d=out/f'compression_{arm}';d.mkdir(exist_ok=True)
            z=validate(d,q,len(q),g)
            R['legal_compress'].append(dict(mode=arm,source=j['side'],steps=k,new_width=z['side'],witness=z))
        print('compress',arm,j['side'],w,k,flush=True)
    inlets=find(P,L,7,span=1.15)
    scenarios=[(min(v[0],w[0]),np.linalg.norm(v[1][:2]-w[1][:2]),i,j) for (i,v),(j,w) in
                 itertools.combinations(enumerate(inlets),2) if np.linalg.norm(v[1][:2]-w[1][:2])>2.65]
    scenarios.sort(reverse=True)
    keep=[]
    for _,_,i,j in scenarios:
        if len(keep)>0 and all(i in p and j in p for p in keep):continue
        keep.append((i,j))
        if len(keep)==4:break
    R['sites']=[(c,p.tolist()) for c,p in inlets]
    for k,(i,j) in enumerate(keep):
        for arm in ('plain','quadrants','shuffled'):
            H,T=solve_pair(P,(inlets[i],inlets[j]),L,arm,k)
            v=try_repair(H)
            W=dict(mode=arm,case=k,sites=[i,j],trace=T)
            if v is not None:
                w,p,g,t=v
                d=out/f'pair_{k}_{arm}';d.mkdir(exist_ok=True)
                z=validate(d,p,len(p),g)
                W.update(side=z['side'],witness=z)
            R['rows'].append(W)
            (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
            print('pair',k,arm,W.get('side'),T[-1]['energy'],flush=True)

if __name__=='__main__':main()
