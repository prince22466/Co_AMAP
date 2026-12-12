"""One fixed paired cold-start experiment; no inputs except the two formulas."""
import json, sys, signal, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import chamber as C

I,J=np.triu_indices(8,1)
R=np.arange(28)
P=np.arange(8)
LO=np.tile([0.,0.,-np.pi],8)
HI=np.tile([C.X,C.Y,np.pi],8)
BOUNDS=list(zip(LO,HI))
GOAL=3e-8

def projections(z):
    """68 exact (nonsmooth) margins, derivative on a selected active branch."""
    x,y,a=z.reshape(8,3).T
    c,s=np.cos(a),np.sin(a)
    h=.5*(np.abs(c)+np.abs(s))
    dh=.5*(np.sign(s)*c-np.sign(c)*s)
    b=np.maximum(abs(c),abs(s))
    db=np.where(abs(c)>=abs(s),-np.sign(c)*s,np.sign(s)*c)
    d=np.empty(68)
    d[:40]=np.r_[x-h,C.X-x-h,y-h,C.Y-y-h,C.W-x-y-b]
    g=np.zeros((68,24))
    g[P,3*P]=1.; g[8+P,3*P]=-1.
    g[16+P,3*P+1]=1.; g[24+P,3*P+1]=-1.
    g[32+P,3*P]=-1.; g[32+P,3*P+1]=-1.
    for offset in range(0,32,8): g[offset+P,3*P+2]=-dh
    g[32+P,3*P+2]=-db
    dx,dy=x[I]-x[J],y[I]-y[J]
    qx=np.stack((c[I],-s[I],c[J],-s[J]))
    qy=np.stack((s[I],c[I],s[J],c[J]))
    proj=qx*dx+qy*dy
    k=np.argmax(abs(proj),axis=0)
    val=proj[k,R]
    nx,ny=np.sign(val)*qx[k,R],np.sign(val)*qy[k,R]
    f,m=np.cos(a[I]-a[J]),np.sin(a[I]-a[J])
    d[40:]=abs(val)-.5*(1.+abs(f)+abs(m))
    axisder=nx*dy-ny*dx
    supportder=.5*(np.sign(m)*f-np.sign(f)*m)
    g[40+R,3*I]=nx; g[40+R,3*J]=-nx
    g[40+R,3*I+1]=ny; g[40+R,3*J+1]=-ny
    g[40+R,3*I+2]=(k<2)*axisder-supportder
    g[40+R,3*J+2]=(k>=2)*axisder+supportder
    return d,g

def quality(d):
    v=np.maximum(0.,GOAL-d)
    return float(v.max()),float(v@v)
class Cap(Exception): pass
class Deadline(Exception): pass

class Store:
    def __init__(self,cap):
        self.cap=cap
        self.n=0; self.best=(float('inf'),float('inf')); self.last=None
    def call(self,x):
        if self.n>=self.cap: raise Cap()
        self.n+=1
        self.last=x.copy()
        self.d,self.g=projections(x)
        val=quality(self.d)
        if val<self.best:
            self.best=val; self.winner=x.copy()
    def objective(self,x):
        self.call(x)
        v=np.minimum(0.,self.d-GOAL)
        return float(v@v),2*(v@self.g)
    def vector(self,x):
        self.call(x)
        return self.d-GOAL
    def grad(self,x):
        if self.last is None or not np.array_equal(self.last,x): self.call(x)
        return self.g

def fit(x,repair):
    store=Store(200 if repair else 600)
    try:
        if repair:
            r=minimize(lambda v:0.,x,jac=lambda v:np.zeros_like(v),
                 constraints=[dict(type='ineq',fun=store.vector,jac=store.grad)],
                 method='SLSQP',bounds=BOUNDS,options=dict(ftol=1e-13,maxiter=200))
        else:
            r=minimize(store.objective,x,jac=True,method='L-BFGS-B',bounds=BOUNDS,
                 options=dict(maxiter=600,maxfun=600,maxls=40,ftol=1e-15,gtol=1e-11))
        reason=str(r.status)
    except Cap:
        reason='cap'
    return dict(calls=store.n,status=reason,max_error=store.best[0],squared=store.best[1],
                final=store.winner.tolist())

def ranking(r):
    return r['max_error'],r['squared'],r['idx']

def launch(key):
    # Reinitialize generator so all starts use identical perturbations by index.
    rng=np.random.Generator(np.random.PCG64(290633))
    noise=np.zeros((64,8,3))
    noise[1:]=rng.uniform(-1.,1.,size=(63,8,3))
    for j,(step,yaw) in enumerate(zip((.18,.45,.82),(np.pi/12,np.pi/6,np.pi/4))):
        noise[1+21*j:22+21*j]*=[step,step,yaw]
    center=np.array(C.full(C.initial(key)))[:,:3].flatten()
    ordinary=[]; repairs=[]
    data=dict(arm=key,complete=False,ordinary=ordinary,repairs=repairs)
    def interrupt(sig,frame):
        raise Deadline()
    signal.signal(signal.SIGPROF,interrupt)
    before=time.process_time()
    signal.setitimer(signal.ITIMER_PROF,90.)
    try:
        for i,kick in enumerate(noise):
            start=np.clip(center+kick.flatten(),LO,HI)
            ordinary.append(dict(idx=i,**fit(start,False)))
        for row in sorted(ordinary,key=ranking)[:8]:
            repairs.append(dict(idx=row['idx'],**fit(np.array(row['final']),True)))
        data['complete']=True
    except Deadline:
        pass
    finally:
        signal.setitimer(signal.ITIMER_PROF,0.)
    print(key,'CPU',round(time.process_time()-before,3),file=sys.stderr)
    return data

if __name__=='__main__':
    dest=Path(sys.argv[1])
    C.need(C.controls()==json.loads(Path(__file__).with_name('controls.json').read_text()),'control')
    for key in ('A','B'):
        result=launch(key)
        (dest/(key+'.json')).write_text(json.dumps(result,sort_keys=True,indent=1)+'\n')
        print(key,result['complete'],len(result['ordinary']),len(result['repairs']))
        if result['ordinary']:
            print({k:v for k,v in min(result['ordinary']+result['repairs'],key=ranking).items()
                   if k!='final'})
