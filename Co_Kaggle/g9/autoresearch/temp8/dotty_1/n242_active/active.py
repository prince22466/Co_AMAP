"""n242 full-unit active SAT branch conversion across both tilted banks."""
import argparse, csv, hashlib, json, math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact,participation,shear
from autoresearch.temp8.dotty_1.vacancy_relax import repair_fixed_axis,repair_uniform
N0=241
N=242
GOAL=15.99995
WIDTHS=(16.095,16.055,16.027,16.010,GOAL,GOAL)
STEPS=(365,465,545,635,720,975)
POWER=(0.,.77,.57,.30,.15,0.)
BASE="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
GATE_SIDE=.64
FIT_COUNT=4
ONE=np.ones(N)
ZERO=np.zeros(N)
def source(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==BASE
    for n,r in groups(path):
        if n==N0: return r
        if n>N0:break
    raise ValueError('missing owned n241')
def vec(t):return np.c_[np.cos(t),np.sin(t)]
def data(P,r=1.48):
    E=cKDTree(P[:,:2]).query_pairs(r,output_type='ndarray')
    i,j=E.T;t=P[:,2];delta=P[j,:2]-P[i,:2]
    u=vec(t);v=np.c_[-u[:,1],u[:,0]]
    axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    z=np.einsum('pik,pk->pi',axes,delta)
    h=.5*(1+abs(np.sin(t[j]-t[i]))+abs(np.cos(t[j]-t[i])))
    signs=np.where(z>=0.,1.,-1.)
    G=abs(z)-h[:,None]
    return i,j,axes*signs[:,:,None],signs,G
def alt(P,old,seed,k):
    i,j,U,sign,g=data(P)
    obj=(i,j)
    owner=np.argmax(g,axis=1)
    ma=g.max(axis=1)
    i_,j_=i,j
    angle0=wrap(old[:,2])
    cc=[]
    for q,(y,z)in enumerate(zip(i_,j_)):
        if not -.24<=ma[q]<=.07:continue
        hi=owner[q]
        gap=g[q,hi]-g[q]
        c=np.abs(U[q]@U[q,hi])
        altok=(gap>.026)&(gap<(.34 if k<=2 else .41))&(c<.993)
        if not altok.any():continue
        a=min(np.flatnonzero(altok),key=lambda j:(gap[j],int(j//2==hi//2)))
        T=(P[y,:2]+P[z,:2])*.5
        oldtags=np.array([angle0[y],angle0[z]])
        off_axis=max(abs(oldtags))>.16
        mixed=abs(wrap(P[y,2]-P[z,2]))>.105
        mark=int(oldtags[np.argmax(abs(oldtags))]<0)
        region=('minus'if mark else 'plus')if off_axis else 'axis'
        enters=z==N-1
        merit=gap[a]+.06*ma[q]-(.03 if mixed else 0)-(.06 if enters else 0)
        # Drive branches out from entrance towards opposing inner banks.
        dist=np.linalg.norm(T-P[-1,:2])
        if k%2:merit+=.006*min(dist,12.)
        else:merit-=.003*min(dist,12.)
        merit+=.003*math.sin(5.2*seed+0.65*y+0.8*z)
        cc.append((merit,int(y),int(z),int(a),int(sign[q,a]),int(hi),int(sign[q,hi]),region,T,float(g[q,a]),float(ma[q])))
    cc.sort(key=lambda t:(t[0],t[1],t[2]))
    choose=[];done=set();cap=3 if k<=2 else 4
    for group in ('plus','minus','axis'):
        got=0
        for line in cc:
            y,z=line[1:3]
            if line[7]!=group or y in done or z in done:continue
            if any(np.linalg.norm(line[8]-v[8])<1.38 for v in choose):continue
            choose.append(line);done.update((y,z));got+=1
            if got>=cap:break
    return choose
def masks(C):
    if not C:return (np.empty(0,dtype=int),)*6
    m=np.asarray([z[1:7]for z in C],dtype=int)
    return tuple(m[:,k]for k in range(6))
def branch(P,C):
    # Signed branch remains a real (sufficient) separation constraint.
    # It can be violated during continuation, never in the exact endpoint.
    i,j,k,s,v,u=C
    a,b=P[i,2],P[j,2];d=b-a
    own=np.where(k<2,a,b)+(k%2)*np.pi/2
    n=vec(own)*s[:,None]
    m=np.c_[-n[:,1],n[:,0]]
    xy=P[j,:2]-P[i,:2]
    h=.5*(1+abs(np.sin(d))+abs(np.cos(d)))
    proj=np.einsum('pi,pi->p',n,xy)
    G=proj-h
    def gg(ky,sy):
        t=np.where(ky<2,a,b)+(ky%2)*np.pi/2
        n=vec(t)*sy[:,None]
        return np.einsum('pi,pi->p',n,xy)-h
    orig=gg(v,u)
    pen=np.maximum(0.,2e-6-G)
    w=.5*(np.cos(d)*np.sign(np.sin(d))-np.sin(d)*np.sign(np.cos(d)))
    rot=np.einsum('pi,pi->p',m,xy)
    g=np.zeros_like(P)
    k2=2.*pen
    for t in (0,1):
        g[:,t]=np.bincount(i,weights=k2*n[:,t],minlength=len(P))-np.bincount(j,weights=k2*n[:,t],minlength=len(P))
    g[:,2]=np.bincount(i,weights=-k2*(w+np.where(k<2,rot,0.)),minlength=len(P))
    g[:,2]+=np.bincount(j,weights=-k2*(-w+np.where(k>=2,rot,0.)),minlength=len(P))
    return float(pen@pen),g,G,orig
def fit(P,W,step,C,mode):
    M=masks(C)
    def f(X):
        Q=X.reshape((N,3))
        E,G,peak=shear.value(Q,ONE,ZERO,W)
        if mode and len(C) and POWER[step]:
            B,J,_,_=branch(Q,M)
            E+=POWER[step]*B;G+=POWER[step]*J
        return E,G.ravel()
    r=minimize(f,P.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=STEPS[step],ftol=1e-18,gtol=4e-10,maxls=38))
    q=r.x.reshape((N,3))
    energy,_,peak=shear.value(q,ONE,ZERO,W)
    v=dict(nit=int(r.nit),native_energy=energy,native_peak=peak)
    if C:
        _,_,a,b=branch(q,M)
        v.update(selected_branches=len(C),alternative_satisfied=int(np.count_nonzero(a>1e-7)),
                  genuine_flips=int(np.count_nonzero((a>1e-7)&(b<-1e-5))),
                  original_axes_failed=int(np.count_nonzero(b<-1e-5)))
    return q,v
def repair(P):
    x=center(P);x[:,:2]+=8.7
    a,b=repair_fixed_axis(x);c,d=repair_uniform(x)
    out=[]
    for p,w,k in ((a,b,'fixed_axis'),(c,d,'uniform')):
        if w is None or w>19.:continue
        p=center(p);p[:,:2]*=1+1.1e-7
        a,b,c,d=bounds(p);w=max(c-a,d-b)+3e-7
        p[:,:2]+=w/2
        out.append((w,p,k))
    return min(out,key=lambda a:a[0])if out else None
def job(data):
    old,site,case=data
    p0=np.r_[old,site[None,:]]
    E0=contact(p0)
    out=[]
    for mode in (False,True):
        q=p0.copy();C=[];hist=[];A=[]
        for k,W in enumerate(WIDTHS):
            if k in (1,2,3):C=alt(q,p0,case,k)
            q,r=fit(q,W,k,C,mode)
            lab=contact(q)
            r.update(W=W,stage=k,branches=[list(t[1:8])+[list(t[8]),*t[9:]]for t in C],
                     edges_added=len(lab-E0),edges_lost=len(E0-lab))
            if k in (2,4,5):
                v=repair(q)
                if v is not None:
                    r['legalizer_side']=v[0];r['legalizer']=v[2]
                    A.append((v[0],v[1],r))
            hist.append(r)
        z=min(A,key=lambda x:x[0])if A else None
        out.append((dict(arm=('active'if mode else 'control'),trace=hist),z))
    return case,out
def derivative_check(P):
    rng=np.random.default_rng(81404)
    q=P[:12].copy();q[:,2]+=rng.normal(0,.15,12);q[:,:2]=rng.normal(0,.32,(12,2))
    C=([0,2,4],[1,3,5],[1,2,3],[1,-1,1],[0,1,1],[1,1,-1])
    C=tuple(np.array(v)for v in C)
    v=rng.normal(size=q.shape);f,J,_,_=branch(q,C);h=1e-7
    d=(branch(q+h*v,C)[0]-branch(q-h*v,C)[0])/(2*h)
    z=abs(float(np.sum(v*J))-d);assert z<1e-6
    return z
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(N=N,source_count=N0,strict=16.,fit_widths=WIDTHS,min_initial_inlet_side=GATE_SIDE,max_inlet_trials=FIT_COUNT,
              true_units_from_start=True,untreated_control='same inlet and full release only, same optimization budgets',
              accepted_only_if_four_route_exact_below16=True,cores=2)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    raw=source(z.baseline);P=center(np.asarray(raw,float));src=routes(N0,raw)
    assert src['decimal']['side'] is not None
    q0=P.copy();q0[:,:2]*=1+5e-8
    shadow=routes(N0,[tuple(format(y,'.17g')for y in x)for x in q0]);assert all(t['side']for t in shadow.values())
    D0=dict(spec=spec,source=src,source_shadow_four_route=shadow,analytic_branch_grad_error=derivative_check(P),inlets=[],runs=[])
    # The source-owned widest frozen inlet screening is only for meaningful
    # initialization, not an upper bound or a legal full entrant.
    inlets=shear.find(P,GOAL,FIT_COUNT,span=1.7)
    D0['inlets']=[dict(side=x,pose=q.tolist(),full_unit_max_initial_overlap=float(max(np.maximum(gaps(np.r_[P,q[None,:]])[1],0.),default=0.)))for x,q in inlets]
    D0['inlet_gate_pass']=bool(inlets and inlets[0][0]>=GATE_SIDE)
    (D/'receipt.json').write_text(json.dumps(D0,indent=2)+'\n')
    if not D0['inlet_gate_pass']:return
    shear.native(D)
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(job,[(P,q,i)for i,(s,q)in enumerate(inlets)if s>=GATE_SIDE]))
    for i,rs in R:
        U=[]
        for r,q in rs:
            if q is not None:
                W,P1,k=q
                r['witness']=exact(P1,W,D,f'inlet{i}_{r["arm"]}')
                r['selected_stage']=k['stage']
            U.append(r)
        D0['runs'].append(dict(inlet=i,arms=U))
    (D/'receipt.json').write_text(json.dumps(D0,indent=2)+'\n')
if __name__=='__main__':main()
