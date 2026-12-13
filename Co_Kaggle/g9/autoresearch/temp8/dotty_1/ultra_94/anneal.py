"""Triangular grain contacts survive shape annealing; no axis pose bank or archived geometry."""
import argparse,ctypes as C,math,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from ..vacancy_relax import repair_fixed_axis,repair_uniform,check
from ..ultra_exchange.multi_exchange import gate
S=Path(__file__).parent
native=C.CDLL(str(S.resolve()/'rounded.so'))
ptr=np.ctypeslib.ndpointer(np.float64,flags='CONTIGUOUS')
native.ev2.argtypes=[C.c_int,ptr,C.c_double,C.c_double,C.c_double,ptr];native.ev2.restype=C.c_double
native.gap.argtypes=[C.c_double]*6;native.gap.restype=C.c_double
def shape(t,area):
    a=t;r=(1.-t)/np.sqrt(np.pi)
    s=np.sqrt(area/(a*a+4*a*r+np.pi*r*r))
    return s*a*.5,s*r
def roll(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,s],[-s,c]])
def evaluate(p,L,t,area):
    b,r=shape(t,area)
    pp=np.ascontiguousarray(p.reshape(-1,3));g=np.empty_like(pp)
    e=native.ev2(len(pp),pp,L,b,r,g)
    return e,g
def fit(p,L,t,area,steps,align=None):
    if align is not None:
        angle=np.array(align,dtype=float)
    b,r=shape(t,area)
    def f(z):
        q=np.ascontiguousarray(z.reshape(-1,3));g=np.empty_like(q);e=native.ev2(len(q),q,L,b,r,g)
        if align is not None:
            reg=1.5e-3*max(0.,1-t)
            d=q[:,2]-angle
            e+=reg*np.sum(1-np.cos(4*d));g[:,2]+=4*reg*np.sin(4*d)
        return e,g.ravel()
    result=minimize(f,p.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=3e-15,gtol=4e-9,maxls=40))
    q=result.x.reshape(-1,3)
    return q,float(evaluate(q,L,t,area)[0]),int(result.nit)
def verify_kernel():
    rng=np.random.default_rng(945817)
    theta=np.linspace(0,2*np.pi,32768,endpoint=False);u=np.c_[np.cos(theta),np.sin(theta)]
    error=0.;small=1.
    for i in range(120):
        x,y=rng.uniform(-1.35,1.35,2);a,c=rng.uniform(-np.pi,np.pi,2);b,r=shape(rng.uniform(),rng.uniform(.8,1))
        w=abs(u@roll(a).T)+abs(u@roll(c).T)
        spaced=float(np.max(u@np.array([x,y])-b*w.sum(axis=1)-2*r))
        exact=native.gap(x,y,a,c,b,r)
        e=exact-spaced;small=min(small,e);error=max(error,e)
        if e<-2e-10 or e>2e-4:raise RuntimeError(('circle support',exact,spaced,b,r))
        disk=native.gap(x,y,a,c,0.,.5)
        assert abs(disk-(math.hypot(x,y)-1))<2e-14
    eps=5e-7;err=0.
    for i in range(40):
        xy=rng.uniform(-.72,.72,(4,2));aa=rng.uniform(-.5,.5,(4,1));q=np.c_[xy,aa]
        d=rng.normal(size=q.shape)
        t=(.13,.53,.9,1.)[i%4];L=2.27
        g=(evaluate(q+eps*d,L,t,1)[0]-evaluate(q-eps*d,L,t,1)[0])/(2*eps)
        direct=np.sum(evaluate(q,L,t,1)[1]*d);err=max(err,abs(g-direct))
    assert err<2e-5,err
    return dict(max_excess_above_normal_grid=error,max_lower_gap=small,max_grad_error=err,normal_checks=120,derivative_checks=40)
def control(out):
    L=2+1/np.sqrt(2)+2e-6
    m=L/2-.5
    base=np.array([(i*m,j*m,0.) for i in (-1,1) for j in (-1,1)]+[(0,0,np.pi/4)])
    safe=repair_uniform(base)[0];r,W=check(safe)
    assert W<2.70712
    d=dict(analytic=gate(out/'analytic5.csv',5,r))
    rng=np.random.default_rng(94374)
    p=base+rng.normal(0,[.043,.038,.034],base.shape)
    q=p.copy()
    for lam,box in ((.05,2.77),(.35,2.76),(.65,2.74),(.89,2.729),(1.,2.708),(1.,L)):
        q,_,_=fit(q,box,lam,1.,650,base[:,2])
    q[:,:2]+=L/2
    q,W=repair_fixed_axis(q)
    if W is None:raise RuntimeError("analytic control refit failed")
    rr,ss=check(q)
    assert ss is not None and ss<2.70803,ss
    d['recovery']=gate(out/'recovered5.csv',5,rr)
    return d
def source(trial,mode,L):
    rng=np.random.default_rng(943111+trial)
    pitch=.96+rng.uniform(-.024,.027)
    cell=np.array([(i+.5*(j%2),j*np.sqrt(3)/2) for i in range(-19,20) for j in range(-19,20)])*pitch
    phases=np.linspace(-.20,.20,12)
    alpha=phases[trial%12]
    if mode=='crystal':
        p=cell@roll(alpha)+rng.uniform(-.3,.3,(1,2))
        orient=np.full(len(p),alpha+np.pi/6)
    else:
        normal=roll((trial%5)*np.pi/7)[0]
        u=(trial//2)%2
        q=np.array([cell@roll(alpha+b*(.13+.05*(trial%3)))+rng.uniform(-.33,.33,(1,2)) for b in (-1,1)])
        cut=.20-rng.uniform(-.5,.5)
        p0=q[0][q[0]@normal<=cut];p1=q[1][q[1]@normal>cut]
        p=np.r_[p0,p1]
        orient=np.r_[np.full(len(p0),alpha+np.pi/6-.21),np.full(len(p1),alpha+np.pi/6+.21)]
        if mode=='knitted':
            d=p@normal
            scale=(.26+.12*(trial%3))*np.exp(-d*d/2.6)
            p+=scale[:,None]*np.column_stack((np.sin(p[:,1]*.83),np.cos(p[:,0]*.91)))
            orient+=.25*np.sin(d*1.7)
    wall=L/2-.49
    inside=np.max(abs(p),axis=1)<wall
    points=p[inside];orient=orient[inside]
    if len(points)<94:
        raw=np.argmax(abs(p),axis=1)
        dist=np.max(abs(p),axis=1)
        ids=np.argsort(dist)
        x=ids[:94]
        points=p[x];orient=orient[:len(p[x])] if len(orient)==94 else np.full(len(x),alpha+np.pi/6)
        points*=wall/np.max(abs(points))
    else:
        # Keep approximately equal populations in four quadrants, with enough edge freedom
        # for collectively moving contact lines rather than deleting randomized hex rows.
        score=(np.sqrt(np.sum((points/wall)**2,axis=1))-.5*rng.random(len(points)))
        if trial%3==1:score+=.16*np.abs(points[:,0]*points[:,1])/wall**2
        if trial%3==2:score+=.30*np.exp(-np.linalg.norm(points,axis=1)**2)
        ix=np.argsort(score)[:94];points=points[ix];orient=orient[ix]
    p=np.c_[points,orient]+rng.normal(0,[.012,.012,.017],(94,3))
    return p,orient
def run(args):
    O=Path(args.out);O.mkdir(parents=True,exist_ok=True)
    start=time.time()
    R=dict(kernel=verify_kernel(),controls=control(O),records=[],best={})
    print('positive control 5',R['controls']['recovery']['raw'][2],flush=True)
    (O/'receipt.json').write_text(json.dumps(R,indent=2))
    for trial in range(args.trials):
        # Matched centers, orientations, area schedule, boxes and step limits.
        mode=('crystal','grain','knitted')[trial%3]
        p,ref=source(trial,mode,9.98)
        for arm in ('rounded','direct'):
            q=p.copy();stages=[]
            for j,(box,t,A,steps) in enumerate(((9.98,.00,.79,330),(9.98,.20,.82,350),(9.98,.42,.865,410),(9.98,.66,.92,470),(9.98,.84,.965,520),(9.98,1.,1.,650),(9.98,1.,1.,790),(9.98,1.,1.,900))):
                lam=t if arm=='rounded' else 1.
                q,e,n=fit(q,box,lam,A,steps,ref if arm=='rounded' else None)
                stages.append(dict(box=box,area=A,shape=lam,error=e,iterations=n))
            fold=abs((q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
            exact_p,L=repair_fixed_axis(np.c_[q[:,:2]+5.,q[:,2]])
            if L is None:exact_p,L=repair_uniform(q)
            rows,side=check(exact_p) if L is not None else (None,None)
            rec=dict(mode=mode,trial=trial,arm=arm,stages=stages,angle_mean_deg=float(np.rad2deg(fold.mean())),above_pt1deg=int(sum(fold>np.radians(.1))),repaired=side)
            print('trial',trial,mode,arm,'loss',stages[-1]['error'],'mean°',rec['angle_mean_deg'],'side',side,flush=True)
            R['records'].append(rec)
            if side is not None and (arm not in R['best'] or side<R['best'][arm]['side']):
                R['best'][arm]=dict(side=side,route=gate(O/f'best94_{arm}.csv',94,rows),trial=trial,mode=mode)
            R['elapsed']=time.time()-start
            (O/'receipt.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--trials',type=int,default=10)
    a.add_argument('--out',required=True)
    run(a.parse_args())
