"""Interior four-lobed equal-area parallelogram shear and true-square reversal."""
import argparse,ctypes as C,hashlib,itertools,json,math,subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree,Delaunay
from autoresearch.common.geometry import groups
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate,fold
from ..vacancy_relax import repair_fixed_axis,repair_uniform
from ..ultra_58_crop.crop import BASE

L=9.99995
PARSER_GUARD=1.1e-7
LIB=None
ptr=np.ctypeslib.ndpointer(np.float64,flags='CONTIGUOUS')
MODES=('plain','quadrants','shuffled')

def native(out):
    global LIB
    S=Path(__file__).with_name('shear.cpp');O=out/'shear.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(S),'-o',str(O)],check=True)
    lib=C.CDLL(str(O.resolve()));LIB=lib
    lib.pack.argtypes=[C.c_int,ptr,ptr,ptr,C.c_double,ptr,C.POINTER(C.c_double)]
    lib.pack.restype=C.c_double

def value(p,size,shear,L):
    q=np.ascontiguousarray(p.reshape(-1,3));g=np.empty_like(q);x=C.c_double()
    u=LIB.pack(len(q),q,size,shear,L,g,C.byref(x))
    return float(u),g,float(x.value)

def test_gradient():
    g=np.random.default_rng(85592)
    worst=0.;peak=0.
    for _ in range(32):
        p=g.normal(0,.63,(6,3));s=g.uniform(.52,1,6);h=g.uniform(-.26,.26,6)
        direction=g.normal(0,1.,p.shape);direction/=np.linalg.norm(direction)
        f,grad,_=value(p,s,h,2.4)
        d=float(np.sum(grad*direction));dx=1e-6
        e=(value(p+dx*direction,s,h,2.4)[0]-value(p-dx*direction,s,h,2.4)[0])/(2*dx)
        worst=max(abs(d-e),worst)
    assert worst<2e-6,worst
    return worst

def center(P):
    Q=P.copy();V=verts(Q).reshape(-1,2);Q[:,:2]-=.5*(V.max(axis=0)+V.min(axis=0))
    return Q

def support(t):return np.abs(np.cos(t))+np.abs(np.sin(t))

def clearance(P,sites,L):
    # Greatest side for a fixed center/angle relative to motionless old unit squares.
    p=P[:,2];a=sites[:,2];delta=sites[:,None,:2]-P[None,:,:2]
    frame=np.stack(np.broadcast_arrays(p[None,:],p[None,:]+np.pi/2,a[:,None],a[:,None]+np.pi/2),axis=2)
    U=np.stack((np.cos(frame),np.sin(frame)),axis=3)
    proj=2*np.abs(np.einsum('ijk,ijlk->ijl',delta,U))
    sh=support(p[None,:]-a[:,None])
    o=np.stack((sh,sh,np.ones_like(sh),np.ones_like(sh)),axis=2)
    t=np.stack((np.ones_like(sh),np.ones_like(sh),sh,sh),axis=2)
    per=np.max((proj-t)/o,axis=2).min(axis=1)
    wall=(L-2*np.max(abs(sites[:,:2]),axis=1))/support(a)
    return np.minimum(wall,per)

def find(P,L,count,span=.76):
    # Dense initial aperture screen; then independently optimize the
    # actual fixed-entrant clearance at each distinct high-capacity site.
    x=np.arange(-L/2+.24,L/2-.20,.15)
    Y=np.array(list(itertools.product(x,x)))
    a=np.deg2rad([0.,-13.,13.,-23.,23.,-32.,32.,45.])
    best=[]
    for j in range(0,len(Y),128):
        D=np.c_[np.repeat(Y[j:j+128],len(a),axis=0),np.tile(a,len(Y[j:j+128]))]
        Q=clearance(P,D,L)
        best.extend((float(v),p.tolist()) for v,p in zip(Q,D) if v>.25)
    best.sort(key=lambda t:-t[0])
    out=[]
    for old,p in best:
        q=np.array(p)
        if any(np.linalg.norm(q[:2]-v[1][:2])<span for v in out):continue
        f=minimize(lambda a:-float(clearance(P,np.array(a)[None,:],L)[0]),q,
                   method='Nelder-Mead',options=dict(maxiter=120,xatol=2e-6,fatol=2e-8),
                   bounds=[(q[0]-.23,q[0]+.23),(q[1]-.23,q[1]+.23),(q[2]-.16,q[2]+.16)])
        q=f.x
        if any(np.linalg.norm(q[:2]-v[1][:2])<span for v in out):continue
        out.append((-float(f.fun),q))
        if len(out)==count:break
    return out

def field(P,site,mode,seed):
    if mode=='plain':return np.zeros(len(P)+1)
    theta=-np.deg2rad(24.)
    c,s=np.cos(theta),np.sin(theta)
    uv=(P[:,:2]-site[:2])@np.array([[c,-s],[s,c]])
    u,v=uv.T
    z=np.exp(-(u*u+v*v)/(2*2.35**2))*np.tanh(.98*u)*np.tanh(.98*v)
    z*=np.where(fold(P[:,2])>.19,1.,.53)
    if np.max(abs(z))>1e-12:z/=np.max(abs(z))
    z*=(-1 if seed%2 else 1)
    if mode=='shuffled':
        g=np.random.default_rng(90291+seed)
        # Match histogram within the upright and tilted material separately.
        for marker in (fold(P[:,2])>.19,fold(P[:,2])<=.19):z[marker]=g.permutation(z[marker])
    return np.r_[z,0.]

def regular_contact(P,shear=None):
    if shear is None:
        i,j=cKDTree(P[:,:2]).query_pairs(1.48,output_type='ndarray').T
        g=sat_pairs(P,P,i,j)
        return {(int(a),int(b)) for a,b,v in zip(i,j,g) if v<.038}
    raise NotImplementedError

def solve(P,shear_sites,L,mode,seed,steps=1.):
    init,site=shear_sites
    start=np.r_[P,site[None,:]]
    H=field(P,site,mode,seed);f=np.ones(len(start))
    current=start.copy();trace=[]
    old_edges=regular_contact(P)
    old_p=P.copy()
    # Full size reached at exactly zero shear; no deformed output can pass.
    amp=(0.,.10,.20,.245,.17,.085,0.,0.,0.)
    stages=(0.,.18,.34,.52,.71,.86,1.,1.,1.)
    its=(180,260,300,360,470,510,720,880,950)
    for k0,(step,g,it) in enumerate(zip(stages,amp,its)):
        ss=max(.08,min(1.,init-.014))
        f[-1]=ss+(1.-ss)*step
        K=np.ascontiguousarray(g*H)
        w=(.14,.095,.07,.032,.016,.006,.003,0.,0.)[k0]
        penalty=(.003,.002,.001,.0005,.00025,.0001,0.,0.,0.)[k0]
        def fun(z):
            p=z.reshape(-1,3)
            e,grad,_=value(p,f,K,L)
            d=p[-1,:2]-site[:2]
            M=p[:-1,:2]-old_p[:,:2]
            if w:
                e+=w*np.dot(d,d);grad[-1,:2]+=2*w*d
            if penalty:
                e+=penalty*np.sum(M*M)
                grad[:-1,:2]+=2*penalty*M
            return e,grad.ravel()
        R=minimize(fun,current.ravel(),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=int(it*steps),ftol=1e-19,gtol=4e-10,maxls=40,maxcor=13))
        current=R.x.reshape(-1,3);e,_,p=value(current,f,K,L)
        edge_now=regular_contact(current[:-1])
        trace.append(dict(k=k0,shear=max(abs(K)),entrant_side=float(f[-1]),energy=e,peak=p,
                          new_contacts=len(edge_now-old_edges),lost_contacts=len(old_edges-edge_now),
                          iterations=int(R.nit),status=int(R.status)))
    assert np.all(f==1.) and np.all(K==0.)
    return current,trace

def try_repair(P):
    # Both repairs serve as valid geometric lower witnesses at their actual
    # widths, never classify a raised-width repaired layout as a target hit.
    x=(P.copy());x[:,:2]+=6.
    a,b=repair_fixed_axis(x)
    c,d=repair_uniform(x)
    out=[]
    for p,w,k in ((a,b,'fixed_axis'),(c,d,'uniform')):
        if w is None or intra(p)<1.9e-8:continue
        p=center(p);p[:,:2]*=1+PARSER_GUARD
        v=verts(p).reshape(-1,2)
        w0=float(np.ptp(v,axis=0).max())
        L0=w0+3e-7
        p[:,:2]+=L0/2
        if intra(p)>2e-8:
            out.append((w0,p,L0,k))
    return None if not out else min(out,key=lambda a:a[0])

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--seeds',type=int,default=5)
    a.add_argument('--steps',type=float,default=1.);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True);native(out)
    b=(Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:center(np.array(r,float)) for n,r in groups(b) if n in (88,89,90)}
    P=D[90]
    R=dict(official=V20,baseline=BASE,grad_error=test_gradient(),width=L,controls=[],production=[],best={})
    # Positive recovery uses actual held-out donor tiles, and the blind
    # aperture rank does not read their original locations or angles.
    k0=int(np.flatnonzero(fold(P[:,2])>.3)[12])
    k1=int(np.argmin(np.linalg.norm(P[:,:2]-[-2.2,-2.5],axis=1)+(fold(P[:,2])>.1)*3))
    for k in (k0,k1):
        kept=np.delete(P,k,axis=0)
        s=find(kept,L,1)[0]
        rr=dict(removed=k,start=s[0],r=[])
        for arm in MODES:
            B,T=solve(kept,s,L,arm,k,steps=args.steps)
            v=try_repair(B); rec=dict(arm=arm,trace=T)
            if v is not None:
                w,p,l,t=v
                rec.update(side=w,repair=t)
                if w<10:
                    d0=out/f'recover_{k}_{arm}';d0.mkdir(exist_ok=True)
                    rec['witness']=validate(d0,p,len(p),l)
            rr['r'].append(rec)
        R['controls'].append(rr);print('control',k,[r.get('side') for r in rr['r']],flush=True)
    (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
    acc=find(P,L,args.seeds);R['sites']=[(c,w.tolist()) for c,w in acc]
    print('inlets',[(p,xy.tolist()) for p,xy in acc],flush=True)
    for j,s in enumerate(acc):
        for arm in MODES:
            B,T=solve(P,s,L,arm,j,steps=args.steps)
            v=try_repair(B);rec=dict(arm=arm,seed=j,trace=T)
            if v is not None:
                w,p,l,t=v
                rec.update(side=w,repair=t)
                d0=out/f'production_{j}_{arm}';d0.mkdir(exist_ok=True)
                V=validate(d0,p,len(p),l)
                rec['witness']=V
                if arm not in R['best'] or V['side']<R['best'][arm]['side']:
                    R['best'][arm]=dict(side=V['side'],site=j,file=f'{d0.name}/{V["file"]}')
            R['production'].append(rec)
            (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
            print('production',j,arm,rec.get('side'),T[-1]['energy'],T[-1]['new_contacts'],flush=True)
    # First extend a real n91 ONLY after it is officially verified in all parsers.
    v=[b for b in R['best'].values() if b['side']<10.]
    if v:
        best=min(v,key=lambda b:b['side'])
        PP=center(np.array(list(groups(out/best['file']))[0][1],float))
        R['n92']=[]
        for j,s in enumerate(find(PP,9.99995,2)):
            for arm in ('plain','quadrants'):
                B,T=solve(PP,s,9.99995,arm,j,steps=args.steps)
                key=out/f'n92_{j}_{arm}';key.mkdir(exist_ok=True)
                ans=try_repair(B)
                v=dict(seed=j,arm=arm,trace=T)
                if ans is not None:
                    w,p,l,t=ans
                    v['witness']=validate(key,p,len(p),l)
                R['n92'].append(v)
                (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')

if __name__=='__main__':main()
