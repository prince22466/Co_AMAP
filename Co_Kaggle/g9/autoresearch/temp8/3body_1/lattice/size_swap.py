"""Area-preserving temporary size exchange as a contact-rearrangement probe."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from pilot import center,half,margin
from refit import checks,refit
from relax import relax

GOAL=14.990
PAD=2e-8

def projections(a,b,sa,sb):
    ang=np.c_[a[:,2],a[:,2]+np.pi/2,b[:,2],b[:,2]+np.pi/2]
    u=np.stack([np.cos(ang),np.sin(ang)],axis=2)
    d=np.einsum('ic,ikc->ik',a[:,:2]-b[:,:2],u)
    g=abs(d)-half(a[:,2,None]-ang)*sa[:,None]-half(b[:,2,None]-ang)*sb[:,None]
    return g,u,d

def soft_fit(p,L,sizes):
    n=len(p)
    i,j=cKDTree(p[:,:2]).query_pairs(2.6,output_type='ndarray').T
    sa,sb=sizes[i],sizes[j]
    h=2e-6
    e=np.array([0.,0.,h])
    def obj(x):
        q=x.reshape(n,3)
        a,b=q[i],q[j]
        g,u,d=projections(a,b,sa,sb)
        k=g.argmax(axis=1)
        ix=np.arange(len(k))
        residual=np.maximum(PAD-g[ix,k],0.)
        live=residual>0
        z=-2*residual[live]
        dirs=u[ix,k][live]*np.sign(d[ix,k][live,None])
        q0,q1=a[live],b[live]
        f0,f1=sa[live],sb[live]
        def m(a,b):return projections(a,b,f0,f1)[0].max(axis=1)
        da=(m(q0+e,q1)-m(q0-e,q1))/(2*h)
        db=(m(q0,q1+e)-m(q0,q1-e))/(2*h)
        dq=2e-6*(q-p)
        np.add.at(dq,i[live],z[:,None]*np.c_[dirs,da])
        np.add.at(dq,j[live],z[:,None]*np.c_[-dirs,db])
        hq=half(q[:,2,None])*sizes[:,None]
        lo=np.maximum(hq-q[:,:2]+PAD,0.)
        hi=np.maximum(q[:,:2]+hq-L+PAD,0.)
        hq_der=(half(q[:,2]+h)-half(q[:,2]-h))*sizes/(2*h)
        dq[:,:2]+=2*(hi-lo)
        dq[:,2]+=2*(hi+lo).sum(axis=1)*hq_der
        v=residual@residual+np.sum(lo*lo+hi*hi)+1e-6*np.sum((q-p)**2)
        return float(v),dq.ravel()
    delta=np.tile([.36,.36,.33],n)
    r=minimize(obj,p.ravel(),jac=True,method='L-BFGS-B',
               bounds=list(zip(p.ravel()-delta,p.ravel()+delta)),
               options=dict(maxiter=650,ftol=1e-13,gtol=1e-9))
    return r.x.reshape(n,3)

def sites(q):
    i,j=cKDTree(q[:,:2]).query_pairs(1.45,output_type='ndarray').T
    z=np.maximum(-margin(q[i],q[j]),0.)
    press=np.zeros(len(q))
    np.add.at(press,i,z)
    np.add.at(press,j,z)
    h=half(q[:,2,None])
    press+=np.maximum(h-q[:,:2],0.).sum(axis=1)
    press+=np.maximum(q[:,:2]+h-GOAL,0.).sum(axis=1)
    return np.argsort(press,kind='stable')[-16:]

def exchange(n,ids,amp):
    r=np.full(n,np.sqrt((n-len(ids)*(1-amp)**2)/(n-len(ids))))
    r[ids]=1-amp
    assert np.isclose(r@r,n,atol=1e-12)
    return r

def work(job):
    key,mode=job
    rng=np.random.default_rng(key+19)
    grid=np.array([(x+.5,y+.5,0.) for x,y in product(range(15),repeat=2)])
    q=np.delete(grid,rng.choice(len(grid),6,False),axis=0)
    q+=rng.normal(0,[.016,.016,.009],q.shape)
    q,_,_=relax(center(q,GOAL),GOAL,500,.21,.15)
    p=sites(q) if mode=='pressure' else rng.choice(len(q),16,False)
    for L,amplitude in ((15.015,.08),(15.001,.045),(GOAL,.02)):
        q=soft_fit(center(q,L),L,exchange(len(q),p,amplitude if mode!='unit' else 0.))
    q,o,w=relax(center(q,GOAL),GOAL,1100,.22,.21)
    f=refit(center(q,15.07),15.07,.15)
    v=checks(f[1]) if f else {}
    cert=max(float(t['side']) for t in v.values()) if v and all(t['side'] is not None for t in v.values()) else None
    return dict(seed=key,mode=mode,residual=max(o,w),cert_side=cert)

def certificate_control():
    p=np.array([(i*1.04+.5,j*1.04+.5,0.) for i,j in product(range(2),repeat=2)])
    q=soft_fit(center(p,2.1),2.1,exchange(4,[0],.07))
    q,_,_=relax(center(q,2.01),2.01,500,.18,.2)
    result=refit(center(q,2.05),2.05,.10)
    v=checks(result[1])
    assert all(t['side'] and float(t['side'])<2.000001 for t in v.values())
    return v

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    q=np.array([[.5,.5,.1],[1.6,.6,.2]])
    a,b=q[:1],q[1:]
    g=projections(a,b,np.ones(1),np.ones(1))[0].max(axis=1)
    assert np.allclose(g,margin(a,b))
    a=exchange(219,np.arange(16),.08)
    assert a[0]<1<a[-1]
    with ProcessPoolExecutor(5) as pool:
        out=list(pool.map(work,product(range(6),('pressure','random','unit'))))
    p.write_text(json.dumps(dict(goal=GOAL,area_control=float(a@a),control_v20=certificate_control(),cases=out),indent=2)+'\n')

if __name__=='__main__':
    main()
