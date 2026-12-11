"""Release a first-principles 28=4x4+4*(1+2) diagonal-core packing under cyclic constraints."""
import ctypes as C, json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from ..vacancy_relax import repair_fixed_axis, repair_uniform,check
S=Path(__file__).parent
native=C.CDLL(str(S.resolve()/'shells.so')).ev
ptr=np.ctypeslib.ndpointer(np.float64,flags='CONTIGUOUS')
native.argtypes=[C.c_int,ptr,C.c_double,ptr]
native.restype=C.c_double
R90=np.array([[0,1.],[-1.,0]])
def initial():
    L=3+2*math.sqrt(2)
    inner=np.array([[ (i-j)/math.sqrt(2),(i+j-3)/math.sqrt(2),math.pi/4] for i in range(4) for j in range(4)])
    corner=np.array([[L/2-x-.5,L/2-y-.5,0.] for x,y in ((0,0),(1,0),(0,1))])
    p=np.r_[inner,corner]
    return np.array([row for row in p if row[0]>1e-12 and row[1]>-1e-12])
def expand(z,order):
    z=z.reshape((-1,3))
    return np.ascontiguousarray(np.vstack([np.c_[z[:,:2]@np.linalg.matrix_power(R90,k*(4//order)),z[:,2]] for k in range(order)]))
def loss(z,order,L):
    q=expand(z,order)
    grad=np.empty_like(q)
    energy=native(len(q),q,L,grad)
    gs=grad.reshape((order,-1,3))
    g=np.zeros_like(gs[0])
    for k in range(order):
        g[:,:2]+=gs[k,:,:2]@np.linalg.matrix_power(R90,-k*(4//order));g[:,2]+=gs[k,:,2]
    return energy,g.ravel()
def optimize(z,o,L,iterations):
    rs=[np.linalg.matrix_power(R90,k*(4//o)) for k in range(o)]
    def f(z):
        p=z.reshape(-1,3);q=np.empty((o,len(p),3))
        for k,r in enumerate(rs):
            q[k,:,:2]=p[:,:2]@r;q[k,:,2]=p[:,2]
        q=q.reshape(-1,3);grad=np.empty_like(q);energy=native(len(q),q,L,grad)
        gs=grad.reshape((o,-1,3));g=np.zeros_like(gs[0])
        for k,r in enumerate(rs):g[:,:2]+=gs[k,:,:2]@r.T;g[:,2]+=gs[k,:,2]
        return energy,g.ravel()
    fit=minimize(f,z.ravel(),method='L-BFGS-B',jac=True,options=dict(ftol=1e-16,gtol=1e-9,maxiter=iterations,maxls=40))
    return fit.x.reshape(-1,3),float(fit.fun)
def main():
    init=initial()
    assert len(init)==7
    seed=expand(init,4);rng=np.random.default_rng(411724)
    controls=check(repair_uniform(seed)[0])[1]
    eps=1e-6
    probe=init+rng.normal(0,.1,init.shape)
    d=rng.normal(size=init.shape)
    f,g=loss(probe.ravel(),4,5.7)
    fd=(loss((probe+eps*d).ravel(),4,5.7)[0]-loss((probe-eps*d).ravel(),4,5.7)[0])/(2*eps)
    assert abs(fd-g@d.ravel())<1e-5
    results=[];best=(1e9,None);archive=[init]
    for t in range(int(sys.argv[1]) if len(sys.argv)>1 else 30):
        start=init.copy() if t%2==0 or len(archive)==1 else archive[rng.integers(len(archive))].copy()
        amp=(.008,.05,.15,.4,.7)[(t//2)%5]
        start+=rng.normal(0,amp,(len(start),3))
        if t%7 in (5,6):
            # force topology-changing orbit translations, preserving only quarter-turn symmetry initially.
            i=rng.integers(len(start));start[i,:2]=rng.uniform(.1,2.4,2);start[i,2]=rng.uniform(0,np.pi/2)
        q4,f4=optimize(start,4,5.818,400)
        p4=expand(q4,4)
        q2,f2=optimize(p4[:14]+rng.normal(0,.015,(14,3)),2,5.821,600)
        p2=expand(q2,2)
        q1,f1=optimize(p2+rng.normal(0,.003,(28,3)),1,5.824,700)
        choices=[]
        for name,p in [('c4',p4),('c2',p2),('free',q1)]:
            p=p.copy();p[:,:2]+=3
            q,L=repair_fixed_axis(p)
            if L is not None: choices.append((L,name,q))
        if not choices:continue
        L,name,p=min(choices,key=lambda v:v[0]); rec=dict(t=t,span=L,order=name,amp=amp,energies=[f4,f2,f1])
        results.append(rec)
        if f4<.001 and t%5==1:archive.append(q4)
        if L<best[0] and L<6.2:
            rows,side=check(p)
            if rows:
                best=(side,dict(record=rec,rows=rows));print('verified',side,name,t,flush=True)
    print(json.dumps(dict(control=controls,gradient_error=abs(fd-g@d.ravel()),runs=len(results),best=best[0],target=5.8248429128)),flush=True)
    (S/'orbit28.json').write_text(json.dumps(dict(control=controls,gradient_error=abs(fd-g@d.ravel()),records=results,best=best),indent=2))
if __name__=='__main__':main()
