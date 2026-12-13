"""Relax separating normals continuously, after integer face-selection search."""
from disjunctive import *
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
from itertools import product
os.environ['OPENBLAS_NUM_THREADS']='1'
COR=np.array(list(product([-.5,.5],repeat=2)))
K=np.arange(4);PERP=np.array([[0,1.],[-1.,0.]])
def opt(p, frozen=False, maxit=120):
    n=len(p);r=.26
    I,J=np.triu_indices(n,1)
    near=np.linalg.norm(p[J,:2]-p[I,:2],axis=1) < np.sqrt(2)+2*np.sqrt(2)*r+1e-6
    I,J=I[near],J[near];P=len(I)
    def rotation(a):
        u=np.stack([np.cos(a),np.sin(a)],axis=1)
        return u,u@PERP
    au,av=rotation(p[:,2])
    opts=np.stack([au[I],au[J],av[I],av[J]],axis=1)
    diff=p[J,:2]-p[I,:2]
    pr=np.einsum('pi,pki->pk',diff,opts)
    kk=abs(pr).argmax(axis=1);normal=opts[np.arange(P),kk]*np.sign(pr[np.arange(P),kk])[:,None]
    phi=np.arctan2(normal[:,1],normal[:,0]); L=max(abs(p[:,:2]).max()+.71,3.8)
    x0=np.r_[p.ravel(),phi,L]; nv=len(x0);nr=P*16+n*16
    def corners(a):
        u,v=rotation(a)
        return np.einsum('k,ni->nki',COR[:,0],u)+np.einsum('k,ni->nki',COR[:,1],v)
    obj=np.zeros(nv);obj[-1]=1.
    def calc(x,g=False):
        z=x[:3*n].reshape(-1,3);v=corners(z[:,2]);t=x[3*n:-1];u,du=rotation(t)
        V=v+z[:,None,:2]
        D=V[J,None,:,:]-V[I,:,None,:]
        if not g:return np.r_[np.einsum('pi,pabi->pab',u,D).ravel()-PAD,V.ravel(),(x[-1]-V).ravel()]
        der=v@PERP
        jac=np.zeros((nr,nv));idx=np.arange(P*16).reshape(P,4,4);ip=I[:,None,None];jp=J[:,None,None]
        for d in (0,1):
            jac[idx,3*ip+d]=-u[:,d,None,None];jac[idx,3*jp+d]=u[:,d,None,None]
        jac[idx,3*ip+2]=-np.einsum('pi,pki->pk',u,der[I])[:,:,None]
        jac[idx,3*jp+2]=np.einsum('pi,pki->pk',u,der[J])[:,None,:]
        jac[idx,3*n+np.arange(P)[:,None,None]]=np.einsum('pi,pabi->pab',du,D)
        b=np.arange(n*8).reshape(n,4,2)+P*16;m=np.arange(n)[:,None,None]
        jac[b,3*m+np.arange(2)[None,None,:]]=1.
        jac[b,3*m+2]=der
        jac[b+n*8]= -jac[b];jac[b+n*8,-1]=1.
        return jac
    # Finite trust region makes omission of distant pairs exact.
    delta=np.tile([r,r,.35],n)
    if frozen:delta[2::3]=0.
    lb=np.r_[p.ravel()-delta,phi-np.pi/2,3.25]
    ub=np.r_[p.ravel()+delta,phi+np.pi/2,4.35]
    res=minimize(lambda x:x[-1],x0,jac=lambda x:obj,
        method='SLSQP',bounds=Bounds(lb,ub),constraints=[{'type':'ineq','fun':calc,'jac':lambda x:calc(x,True)}],
        options={'ftol':3e-11,'maxiter':maxit})
    return res.x[:3*n].reshape(-1,3),float(res.fun),int(res.status),float(np.min(calc(res.x))),int(res.nit)
def work2(spec):
    tag,p=spec
    p,L,status,slack,it=opt(p)
    check=multiroute(p) if slack>-2e-8 else {}
    return dict(tag=tag,L=L,status=status,slack=slack,it=it,
                v20=check,cert=max(float(x['side']) for x in check.values()) if check and all(x['side'] is not None for x in check.values()) else None),p
def main():
    q=readold(); data=np.load(HERE/'shortlist.npz');pick=[];uniq=set()
    for tag,p,l in zip(data['tag'],data['p'],data['L']):
        sig=(tag.split('-0.')[0],round(l,6))
        if sig in uniq:continue
        uniq.add(sig);pick.append((str(tag),p))
    # start ranked by the finite-angle solve; explicitly include original control.
    starts=[('original-s5',q),*pick[:36]]
    d={'gate_for_reporting_only':3.878058098250354,'runs':[]};best=99.
    with ProcessPoolExecutor(2,mp_context=__import__('multiprocessing').get_context('spawn')) as pool:
        for record,p in pool.map(work2,starts):
            d['runs'].append(record);score=record['cert']
            if score is not None and score<best:
                best=score;d['winner']=record['tag']
                save_candidates(HERE/'nonlinear_winner11.csv',{11:[[format(v,'.17g') for v in row] for row in p]})
                print('new',record['tag'],score,flush=True)
            print(record['tag'],record['it'],record['status'],score,flush=True) if len(d['runs'])%8==0 else None
            save(d,'normal_receipt')
if __name__=='__main__':main()
