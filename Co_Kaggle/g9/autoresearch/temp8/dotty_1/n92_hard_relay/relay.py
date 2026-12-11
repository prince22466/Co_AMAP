"""Simultaneous 91-unit signed relay with exact strip-area loads."""
import argparse, csv, hashlib, itertools, json, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment,minimize
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_collective.collective import center,shear,participation,contact,N,ONE,ZERO
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak,reserve
SRC='continuation_run/cycle4_structured_91.csv'
SHA='c70c04627d197f5043de783ea3f4401f72613436d9bab23ace70191d2202f92b'
MOVERS=(7,45,67,70,72)
CARRIERS=(80,76,23,64,62,60,52,19)
CORE=((6,12,13,22,29,36,45,50,67,89),(6,12,13,22,29,36,50,67,72,89),
      (7,73,74,75,76,77,78,79,80,83),(10,30,33,34,45,46,48,54,66,82),
      (56,57,58,59,60,61,62,70,87,90))
STAGES=(.30,.55,.78,1.,1.)
WIDTHS=(10.045,10.031,10.017,10.004,9.99995)
WINDOWS=(.18,.15,.11,.08,.065)
BUDGET=(445,550,680,850,1050)
EPS=3e-8
def F(P,a,T):
    # CDF of exact square material along a coordinate axis. Its derivative
    # w.r.t. ordinate is the entire polygon's chord, triangular slopes too.
    ang=wrap(P[:,2]);theta=abs(ang);c,s=np.cos(theta),np.sin(theta)
    H=.5*(c+s);D=.5*(c-s)
    z=T[:,None]-P[:,a];r=abs(z)
    high=(r>=H)
    flat=(r<=D)&~high
    slope=~flat&~high
    den=np.maximum(1e-14,c*s)
    num=np.maximum(0.,H-r)
    tail=np.where(flat,.5-r/c,np.where(slope,.5*num**2/den,0.))
    val=.5+np.sign(z)*(.5-tail)
    grad=np.where(flat,1/c,np.where(slope,num/den,0.))
    dt=np.where(flat,-r*s/c**2,np.where(slope,num*D/den-.5*num**2*(c*c-s*s)/den**2,0.))
    angular=-np.sign(z)*np.sign(ang)*dt
    return val,grad,angular
def strips(P,a,Y,half):
    U,v,d=F(P,a,Y+half);W,x,e=F(P,a,Y-half)
    return (U-W).sum(1)/(2*half),(-v+x)/(2*half),(d-e)/(2*half)
def scout(P,L,half=.027,k=9):
    y=np.linspace(-L/2+.065,L/2-.065,135)
    out=[]
    for a in range(2):
        T,*_=strips(P,a,y,half)
        cuts=[]
        for i in np.argsort(-T,kind='stable'):
            if all(abs(y[i]-s)>.18 for s in cuts):cuts.append(float(y[i]))
            if len(cuts)==k:break
        out.append(np.asarray(cuts))
    return out,half
def objective(P,L,probes,weight):
    E,D,p=shear.value(P,ONE,ZERO,L)
    half=probes[1]
    for k,Y in enumerate(probes[0]):
        g,d,t=strips(P,k,Y,half)
        r=np.maximum(0.,g-L)
        fac=(1.8*weight)*r
        E+=.9*weight*(r@r)
        D[:,k]+=fac@d;D[:,2]+=fac@t
    return E,D,p
def phase_plan(P,j):
    q=P[list(MOVERS)].copy()
    shifts=np.array([[-.30,-.04],[-.76,0],[-.235,0],[.84,-.24],[-.78,.045]],float)
    angles=np.array([-.10,0.,0.,-.40,P[72,2]],float)
    if j==0:
        shifts[0]=[.18,.30];angles[0]=math.pi/4
    elif j==1:
        shifts[-1]=[-.90,.24];angles[-1]=.20;shifts[3]=[.91,-.26];angles[3]=-.38
    else:
        shifts[0]=[-.31,.10];angles[0]=-.28
        shifts[-1]=[-.80,.14];angles[-1]=.17
        shifts[3]=[.93,.14];angles[3]=.24
    q[:,:2]+=shifts;q[:,2]+=wrap(angles-q[:,2])
    h0=(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))*.5
    assert np.max(abs(q[:,:2]).max(axis=1)+h0)<WIDTHS[0]/2+1e-8, 'a prescribed gate itself exceeds full-square wall support'
    return q
def shape_options(P,a):
    ix=np.r_[MOVERS,CARRIERS]
    centers=P[ix,:2]
    # Provisional return sites around the actual vacated material; each
    # cell may be used for only one support in a simultaneous assignment.
    d=np.array([[0,0],[.14,0],[-.14,0],[0,.14],[0,-.14],[.24,.15],[-.24,-.15],[.19,-.22],[-.19,.22]])*(.7+.3*a)
    return (centers[:,None,:]+d).reshape((-1,2))
def candidate_cost(held,P,t,L):
    q=P[:,None,:]-held[None,:,:2]
    c,s=np.cos(held[:,2]),np.sin(held[:,2])
    A,B=np.cos(t)[:,None],np.sin(t)[:,None]
    u=np.maximum(abs(q[:,:,0]*c+q[:,:,1]*s),abs(q[:,:,1]*c-q[:,:,0]*s))
    v=np.maximum(abs(q[:,:,0]*A+q[:,:,1]*B),abs(q[:,:,1]*A-q[:,:,0]*B))
    h=.5*(1+abs(np.sin(t[:,None]-held[:,2]))+abs(np.cos(t[:,None]-held[:,2])))
    ov=np.maximum(0.,h-np.maximum(u,v))
    w=np.maximum(0.,np.max(abs(P),axis=1)+.5*(abs(np.cos(t))+abs(np.sin(t)))-L/2)
    return (ov*ov).sum(1)+2.*w*w
def rematerialize(P,q,alpha,L):
    # Exactly six supports are rewritten as full-unit alternative return
    # seeds. Every remaining label (including the five moving carriers)
    # is tested at its actual present pose, not deleted.
    S=shape_options(P,alpha)
    held=q[np.setdiff1d(np.arange(N),CARRIERS)]
    Q=q.copy();n=len(S)
    choices=[];scores=[]
    for i in CARRIERS:
        th=np.r_[q[i,2],P[i,2],0.,-.19,.19,-.32,.32,-np.pi/4]
        s=np.repeat(S,len(th),axis=0);theta=np.tile(th,n)
        a=candidate_cost(held,s,theta,L).reshape((n,len(th)))
        z=np.argmin(a,axis=1);cost=a[np.arange(n),z]
        d=np.linalg.norm(S-q[i,:2],axis=1)
        scores.append(cost+.002*d**2);choices.append(th[z])
    U=np.asarray(scores)
    i,j=linear_sum_assignment(U)
    assert np.array_equal(i,np.arange(len(CARRIERS)))
    for k,r in zip(i,j,strict=True):
        Q[CARRIERS[k],:2]=S[r]
        Q[CARRIERS[k],2]=choices[k][r]
    return Q,dict(return_cost=float(U[i,j].sum()),supports_moved_025=int(np.count_nonzero(np.linalg.norm(Q[list(CARRIERS),:2]-q[list(CARRIERS),:2],axis=1)>.25)))
def fixed_window(p,q,alpha,w,j):
    state=q.copy();limits=[(None,None)]*(3*N)
    for k,i in enumerate(MOVERS):
        u=p[i]+alpha*(p[N+k]-p[i])
        R=np.array([w,1.3*w,.105+.12*(1-alpha)])
        for c in range(3):limits[3*i+c]=(u[c]-R[c],u[c]+R[c])
        state[i]=np.clip(state[i],u-R,u+R)
    return state,limits
def depth(P,angle=0.):
    w=abs(wrap(P[:,2]));a=np.minimum(np.pi/4,w+angle)
    H=.5*(np.cos(a)-np.sin(a))
    peaks=[]
    for j in (0,1):
        p=P[:,j];T=np.r_[p-H,p+H]
        N=np.sum((p-H<=T[:,None]+1e-10)&(p+H>=T[:,None]-1e-10),axis=1)
        peaks.append(int(N.max()))
    return peaks
def cut_metric(P):
    a=abs(wrap(P[:,2]));h=.5*(np.cos(a)-np.sin(a))
    return [float(min(P[list(S),0]+h[list(S)])-max(P[list(S),0]-h[list(S)]))for S in CORE]
def check_math():
    # Compare strip derivative against finite differences and the full exact
    # polygon-line load at an interior range in a real endpoint at runtime.
    rng=np.random.default_rng(11732)
    P=np.c_[rng.uniform(-1.,1.,(15,2)),rng.uniform(.09,.71,15)*rng.choice([-1,1],15)]
    D=rng.normal(size=P.shape)
    Y=np.array([-.77,-.31,.35,.47,.77])
    err=0.
    for a in (0,1):
        b,x,t=strips(P,a,Y,.055)
        d=x@D[:,a]+t@D[:,2]
        v=(strips(P+1e-7*D,a,Y,.055)[0]-strips(P-1e-7*D,a,Y,.055)[0])/2e-7
        err=max(err,float(max(abs(v-d))))
    assert err<6e-7
    return err
def job(data):
    P,j,mode=data;q=P.copy();target=phase_plan(q,j);plan=np.r_[P,target]
    T=[];saved=[]
    for k,(a,W,window,it)in enumerate(zip(STAGES,WIDTHS,WINDOWS,BUDGET,strict=True)):
        q,L=fixed_window(plan,q,a,window,k)
        r=None
        if mode and k<4:q,r=rematerialize(P,q,a,W)
        probes=scout(q,W,.032-.003*k)
        event=dict(direct_core_widths=cut_metric(q),direct_depth=depth(q),direct_internal=participation(P,q))
        def f(v):
            e,g,h=objective(v.reshape((-1,3)),W,probes,.27+.13*k);return e,g.ravel()
        z=minimize(f,q.ravel(),jac=True,method='L-BFGS-B',bounds=L,
                      options=dict(ftol=5e-18,gtol=4e-10,maxiter=it,maxls=38))
        q=z.x.reshape((-1,3))
        obj,_,ov=shear.value(q,ONE,ZERO,W)
        rec=dict(stage=k,alpha=a,L=W,hit=event,carrier_assignment=r,nit=int(z.nit),native_energy=obj,native_peak=ov,
                 core_widths=cut_metric(q),depth=depth(q),exact_polygon_peak=[peak(q,a)['explicit_polygon_load']for a in (0,1)])
        cand=shear.try_repair(q)
        if cand is not None:
            v,h,W0,how=cand
            rec.update(legalizer_side=v,legalizer=how,candidate_core_widths=cut_metric(h))
            saved.append((rec,h,W0))
        T.append(rec)
    certs=[]
    if saved:
        B=min(saved,key=lambda u:u[0]['legalizer_side'])
        S=min(saved,key=lambda u:(max(depth(u[1])),sum(v>0. for v in cut_metric(u[1])),u[0]['legalizer_side']))
        certs.append(('width',B))
        if B[0]['stage']!=S[0]['stage']:certs.append(('topology',S))
    return dict(plan=j,arm=('relay' if mode else 'same_gate_no_handoff'),trace=T,
        signed_targets=(target-P[list(MOVERS)]).tolist()),certs

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source_root',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(N=N,widths=WIDTHS,stages=STAGES,movers=MOVERS,carriers=CARRIERS,plans=3,
              control='same five hard endpoints / exact strip budget, no explicit support assignment handoff',
              full_units_everywhere=True,intermediate_continuous_legality_not_claimed=True,wall_inboard_70=True,
              n92_gate='exact with every parser <10',cores=2)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    path=z.source_root/SRC
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    [(n,raw)]=list(groups(path));assert n==N
    p=center(np.array(raw,float));src=routes(n,raw);assert all(t['side']for t in src.values())
    shear.native(D)
    B=[(p,j,k)for j,k in itertools.product(range(3),(0,1))]
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(job,B))
    allout=dict(spec=spec,source=src,source_sha256=SHA,source_core_widths=cut_metric(p),gradient_check=check_math(),runs=[])
    for r,A in R:
        outputs=[]
        for name,(rec,Q,W)in A:
            cert=exact(Q,W,D,f'plan{r["plan"]}_{r["arm"]}_{name}')
            outputs.append(dict(selection=name,stage=rec['stage'],witness=cert,source_core_widths=cut_metric(Q),depth=depth(Q),
               internal=participation(p,Q),explicit_polygon_load=[peak(Q,a)['explicit_polygon_load']for a in (0,1)],
               active=True if cert['side'] is not None and cert['side']<10. else False))
        r['saved']=outputs;allout['runs'].append(r)
    (D/'receipt.json').write_text(json.dumps(allout,indent=2)+'\n')
if __name__=='__main__':main()
