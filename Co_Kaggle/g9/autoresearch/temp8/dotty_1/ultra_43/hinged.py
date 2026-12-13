"""Asymmetric global scaffold: 16 square diamond or four hinged quarter-diamonds + 27 corner pieces."""
import argparse,ctypes as C,itertools,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from ..ultra_exchange.multi_exchange import gate
from ..vacancy_relax import repair_fixed_axis,repair_uniform,check
S=Path(__file__).parent
native=C.CDLL(str(S.resolve()/'constraint.so')).ev
ptr=np.ctypeslib.ndpointer(np.float64,flags='CONTIGUOUS')
native.argtypes=[C.c_int,ptr,C.c_double,ptr];native.restype=C.c_double
R90=np.array([[0,1.],[-1.,0.]])
def rot(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,s],[-s,c]])
def initial(n,L,rng,mode):
    u=math.sqrt(.5)
    core_xy=np.array([[(i-j)*u,(i+j-3)*u,math.pi/4] for i in range(4) for j in range(4)])
    core_group=np.array([2*(i//2)+(j//2) for i in range(4) for j in range(4)])
    if mode=='cropped':
        drop=rng.integers(16)
        core_xy=np.delete(core_xy,drop,axis=0);core_group=np.delete(core_group,drop)
    if mode=='counter':
        for k in (0,3):
            c=core_xy[core_group==k,:2].mean(axis=0)
            a=rng.uniform(-.35,.35)
            core_xy[core_group==k,:2]=(core_xy[core_group==k,:2]-c)@rot(a)+c
            core_xy[core_group==k,2]+=a
    out=list(core_xy);group=list(core_group)
    slots=tuple((x,y) for x in range(3) for y in range(3-x))
    # Three (or four) independently chosen protruding sites on the staircase,
    # some rotated in the opposite direction from the central carpet.
    over=n-len(core_xy)-24
    active=rng.permutation(4)[:over]
    for k in range(4):
        r=np.linalg.matrix_power(R90,k);coords=np.array([(L/2-x-.5,L/2-y-.5,0.) for x,y in slots])
        if k in active:
            i,j=((0,3),(1,2),(2,1),(3,0))[rng.integers(4)]
            off=rng.uniform(-.12,.12,2)
            loc=np.array([L/2-i-.5,L/2-j-.5])+off
            a=rng.choice([0.,-.25,-math.pi/4,math.pi/4])
            coords=np.r_[coords,[[loc[0],loc[1],a]]]
        coords[:,:2]=coords[:,:2]@r
        out.extend(coords);group.extend([4+k]*len(coords))
    p=np.asarray(out)
    assert len(p)==n
    return p,np.array(group)

def f(p,L):
    p=np.ascontiguousarray(p,dtype=float);g=np.empty_like(p)
    val=native(len(p),p,L,g)
    return val,g

def groupsolve(p,gr,L,steps):
    shifts=np.zeros((8,3))
    center=np.array([p[gr==k,:2].mean(axis=0) for k in range(8)])
    off=p[:,:2]-center[gr]
    def pack(z):
        d=z[gr]
        c,s=np.cos(d[:,2]),np.sin(d[:,2])
        rot=np.c_[off[:,0]*c-off[:,1]*s,off[:,1]*c+off[:,0]*s]
        x=np.c_[rot+center[gr]+d[:,:2],p[:,2]+d[:,2]]
        return x,rot
    def objective(z):
        q,turn=pack(z.reshape(8,3));v,g=f(q,L)
        grads=np.c_[g[:,:2],g[:,2]+g[:,1]*turn[:,0]-g[:,0]*turn[:,1]]
        acc=np.zeros((8,3))
        np.add.at(acc,gr,grads)
        return v,acc.ravel()
    t=minimize(objective,shifts.ravel(),jac=True,method='L-BFGS-B',bounds=[(-.9,.9),(-.9,.9),(-.48,.48)]*8,
                 options=dict(maxiter=steps,ftol=1e-14,gtol=4e-9,maxls=40))
    return pack(t.x.reshape(8,3))[0],float(t.fun)
def free(p,L,steps,lock=None):
    if lock is not None:
        k,d=lock;pb=p.copy()
    def objective(z):
        q=z.reshape(-1,3)
        energy,g=f(q,L)
        if lock is not None:
            e=q[k,2]-pb[k,2]
            energy+=d*sum(e*e);g[k,2]+=2*d*e
        return energy,g.ravel()
    o=minimize(objective,p.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1e-16,gtol=3e-9,maxls=40))
    return o.x.reshape(-1,3),float(o.fun)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--trials',type=int,default=18)
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(433625)
    ctl,_=initial(40,4+2*math.sqrt(2),rng,'regular');rows,S0=check(repair_uniform(ctl)[0])
    assert S0 is not None and abs(S0-(4+2*math.sqrt(2)))<3e-7
    receipt=dict(control=gate(o/'control40.csv',40,rows),trials=[],best={})
    # Randomized directional derivative check on a 43-tile seed without exact contacts.
    q,gr=initial(43,7.15,rng,'counter')
    q+=rng.normal(0,.01,q.shape)
    d=rng.normal(size=q.shape)
    err=abs((f(q+1e-6*d,6.98)[0]-f(q-1e-6*d,6.98)[0])/2e-6-np.sum(f(q,6.98)[1]*d))
    assert err<1e-5,err;receipt['gradient_test']=err
    for n in (42,43):
        for i in range(args.trials):
            mode=['regular','counter','cropped'][i%3]
            v,gg=initial(n,7.15,rng,mode)
            v+=rng.normal(0,.004,v.shape)
            for scheme in ('blocks_then_free','free_only'):
                q=v.copy()
                st=[]
                if scheme=='blocks_then_free':
                    q,e=groupsolve(q,gg,7.11,340);st.append(e)
                    q,e=free(q,7.075,480,(gg<4,.016));st.append(e)
                else:
                    q,e=free(q,7.11,340);st.append(e)
                    q,e=free(q,7.075,480);st.append(e)
                for L in (7.025,7.0,6.996,6.98,6.98):
                    q,e=free(q,L,520);st.append(e)
                candidate=q.copy();candidate[:,:2]+=3.5
                d,W=repair_fixed_axis(candidate)
                if W is not None:
                    rows,sc=check(d)
                    if sc is not None and (str(n) not in receipt['best'] or sc<receipt['best'][str(n)]['side']):
                        receipt['best'][str(n)]=dict(side=sc,three_route=gate(o/f'best{n}.csv',n,rows),start=mode,trial=i,scheme=scheme)
                        print('best',n,i,mode,scheme,sc,flush=True)
                receipt['trials'].append(dict(n=n,i=i,mode=mode,scheme=scheme,stages=st,side_lp=W))
                (o/'receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
