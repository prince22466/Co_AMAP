"""n91 contact-rigidity mode switches; true squares before/during/after."""
import argparse, csv, hashlib, io, json, math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.ultra_92_shear import shear
SRC=('paired/compression_shuffled/assembly_91_10.08522.csv',
     'paired/compression_quadrants/assembly_91_10.08588.csv',
     'paired/compression_plain/assembly_91_10.08931.csv')
GOAL=9.99995
WS=(10.070,10.040,10.018,GOAL)
STEPS=(365,475,590,775)
RMS=(.040,.069,.101)
KAPPA=.62
N=91
ONE=np.ones(N)
ZERO=np.zeros(N)
def center(q):
    p=q.copy();l,b,r,t=bounds(p);p[:,:2]-=[(l+r)/2,(b+t)/2];return p
def contact(P,th=.032):
    e,g=gaps(P);return set(map(tuple,e[g>=-th]))
def participation(P,Q):
    # Removing best rigid translation/rotation is stricter than counting
    # world-coordinate drift. Index 90 is the historical entrant.
    a,b=P[:90,:2],Q[:90,:2];am=a.mean(0);bm=b.mean(0)
    U,s,V=np.linalg.svd((a-am).T@(b-bm));J=U@V
    if np.linalg.det(J)<0:U[:,-1]*=-1;J=U@V
    dd=np.linalg.norm((a-am)@J+bm-b,axis=1)
    return dict(internal_006=int(np.count_nonzero(dd>.006)),internal_03=int(np.count_nonzero(dd>.03)),
                internal_rms=float(np.mean(dd**2)**.5))
def vectors(x):
    return np.c_[np.cos(x),np.sin(x)]
def jac(P,L):
    n=len(P)
    ij=cKDTree(P[:,:2]).query_pairs(1.48,output_type='ndarray')
    i,j=ij.T;t=P[:,2];d=P[j,:2]-P[i,:2]
    u=vectors(t);v=np.c_[-u[:,1],u[:,0]]
    A=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    B=np.einsum('pik,pk->pi',A,d)
    k=abs(B).argmax(1);m=np.arange(len(i))
    X=np.sign(B[m,k])[:,None]*A[m,k]
    val=abs(B[m,k])-.5*(1+abs(np.sin(t[j]-t[i]))+abs(np.cos(t[j]-t[i])))
    select=val<=.061
    i,j,k,X,d,val=i[select],j[select],k[select],X[select],d[select],val[select]
    U=np.c_[-X[:,1],X[:,0]]
    dt=t[j]-t[i]
    w=.5*(-np.sin(dt)*np.sign(np.cos(dt))+np.cos(dt)*np.sign(np.sin(dt)))
    w0=np.einsum('pi,pi->p',U,d)
    # A row is the derivative of the selected signed SAT gap. It is not
    # a derivative through a max-tie; signed face is held during the row.
    J=np.zeros((len(i),n*3))
    r=np.arange(len(i))
    J[r,i*3]=-X[:,0];J[r,i*3+1]=-X[:,1]
    J[r,j*3]= X[:,0];J[r,j*3+1]= X[:,1]
    J[r,i*3+2]=(w+np.where(k<2,w0,0.))/KAPPA
    J[r,j*3+2]=(-w+np.where(k>=2,w0,0.))/KAPPA
    cons=[J]
    h=.5*(abs(np.cos(t))+abs(np.sin(t)))
    q=.5*(-np.sin(t)*np.sign(np.cos(t))+np.cos(t)*np.sign(np.sin(t)))
    floor=[val]
    for a in range(2):
        for s in (-1.,1.):
            V=L/2-h-s*P[:,a];ix=np.flatnonzero(V<=.084)
            Z=np.zeros((len(ix),n*3));r=np.arange(len(ix))
            Z[r,3*ix+a]=-s
            Z[r,3*ix+2]=-q[ix]/KAPPA
            cons.append(Z);floor.append(V[ix])
    M=np.row_stack(cons);G=np.r_[tuple(floor)]
    coeff=np.exp(-np.maximum(G,0.)/.06)
    return M,G,coeff,(i,j,k,X)
def gauge(P):
    n=len(P);A=np.zeros((3,n,3));A[0,:,0]=1.;A[1,:,1]=1.
    A[2,:,0]=-P[:,1];A[2,:,1]=P[:,0];A[2,:,2]=KAPPA
    Q,_=np.linalg.qr(A.reshape((3,-1)).T)
    return Q
def mode(P,L,phase,rng,scramble):
    J,V,c,_=jac(P,L)
    H=J.T@(J*c[:,None])
    Q=gauge(P)
    H+=12.*(Q@Q.T)
    vals,vec=np.linalg.eigh(H); U=vec[:,:72]
    old=contact(P)
    candidates=[]
    degree=np.bincount([v for e in old for v in e],minlength=len(P))
    orient=abs(wrap(P[:,2]))>.17
    for s in range(14):
        weights=rng.normal(size=72)/np.power(vals[:72]+.03,.22)
        d=U@weights;d-=Q@(Q.T@d)
        z=d.reshape((-1,3));z[:,2]/=KAPPA
        z*=phase/(np.mean(np.sum(z[:,:2]**2,axis=1))**.5)
        if scramble:
            for a in (False,True):
                for b in (False,True):
                    cells=np.flatnonzero((orient==a)&((degree>=4)==b))
                    z[cells]=z[rng.permutation(cells)]
        for t in (0.56,.80,1.):
            dent=P+t*z
            # This tests the real full squares at each trial; these poses
            # may overlap and are not represented as a physical path.
            E=contact(dent);new=len(E-old);lost=len(old-E)
            M=participation(P,dent)
            f,_,peak=shear.value(dent,ONE,ZERO,L)
            if M['internal_006']<17 or min(new,lost)<4:continue
            directions=t*z.copy();directions[:,2]*=KAPPA
            actual=np.linalg.norm(directions.ravel())
            Jnorm=float(np.linalg.norm(J@directions.ravel())/actual)
            rec=dict(test=s,mode_scale=float(t),new_edges=new,lost_edges=lost,physical_energy=f,physical_peak=peak,
                     contact_rows=len(V),tangent_residual=Jnorm,operator_spectrum_ends=[float(vals[0]),float(vals[71])],
                     actual_rms=float((np.mean(np.sum((t*z[:,:2])**2,axis=1)))**.5),
                     rms_rotation=float(np.mean((t*z[:,2])**2)**.5),**M)
            candidates.append((f+.010*peak+.006*(1.-t)+.02*max(0.,8-min(new,lost)),dent,rec))
    if not candidates:
        return P.copy(),dict(skipped='no mixed new/lost event at required width and participation',contact_rows=len(V))
    _,proposal,rec=min(candidates,key=lambda x:x[0]);rec['screened_valid_events']=len(candidates)
    return proposal,rec
def fit(P,W,maxit):
    def f(z):
        a,b,c=shear.value(z,ONE,ZERO,W)
        return a,b.ravel()
    R=minimize(f,P.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=maxit,ftol=1e-18,gtol=4e-10,maxls=38))
    p=R.x.reshape((N,3));E,_,v=shear.value(p,ONE,ZERO,W)
    return center(p),dict(nit=int(R.nit),calls=int(R.nfev),energy=E,peak=v)
def one(row):
    ix,tr,P=row;results=[]
    for arm in ('structured','scrambled'):
        W=P.copy();seq=[];possible=[]
        for j,(B,C) in enumerate(zip(WS,STEPS,strict=True)):
            event=None
            if j<2:
                rng=np.random.default_rng(815774+22863*ix+124547*tr+51795*j)
                W,event=mode(W,B,RMS[tr]*(.75 if j else 1.),rng,arm=='scrambled')
            W,diag=fit(W,B,C)
            D=participation(P,W)
            tag=dict(stage=j,L=B,fit=diag,move=D,switch=event)
            if j>=1:
                z=shear.try_repair(W)
                if z:
                    w,q,L,way=z
                    tag['legalizer_side']=w;tag['legalizer']=way
                    possible.append((w,q.copy(),L,j,way))
            seq.append(tag)
        if possible:
            best=min(possible,key=lambda z:z[0]);results.append((dict(arm=arm,trace=seq,selected_stage=best[3],
                  selected_legalizer=best[4]),best[1],best[2]))
        else:
            results.append((dict(arm=arm,trace=seq,selected_stage=None),None,None))
    return ix,tr,results
def gradient_check():
    rng=np.random.default_rng(81935)
    P=np.array([[0.,0.,.17],[.91,.198,-.13],[1.8,.34,.25],[-1.,-.51,-.61]])
    z=rng.normal(size=P.shape);z[:,2]/=KAPPA
    M,V,c,(i,j,k,X)=jac(P,3.8)
    def f(Q):
        a=Q[:,2];d=Q[j,:2]-Q[i,:2]
        t=np.where(k<2,a[i],a[j])+(k%2)*np.pi/2
        n=vectors(t)
        sign=np.sign(np.sum(n*X,axis=1))
        g=np.sum(n*d,axis=1)*sign-.5*(1+abs(np.sin(a[j]-a[i]))+abs(np.cos(a[j]-a[i])))
        if len(M)==len(i):return g
        more=[]
        for kk in range(2):
            for s in (-1.,1.):
                hx=.5*(abs(np.cos(P[:,2]))+abs(np.sin(P[:,2])))
                inds=(3.8/2-hx-s*P[:,kk])<=.084
                q=.5*(abs(np.cos(a))+abs(np.sin(a)))
                more.extend((3.8/2-q-s*Q[:,kk])[inds])
        return np.r_[g,more]
    dt=2e-7
    zn=z.copy();zn[:,2]*=KAPPA
    f0=f(P+dt*z);f1=f(P-dt*z)
    B=np.max(abs((f0-f1)/(2*dt)-M@zn.ravel()),initial=0.)
    assert B<8e-6 and len(f0)>0
    return float(B)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source_root',type=Path);a.add_argument('out',type=Path);args=a.parse_args();D=args.out
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(goal_n=91,strict=10.,test=GOAL,stage_widths=WS,stage_max_iterations=STEPS,push_rms=RMS,
              true_unit_throughout=True,min_participating_old_labels=17,old_label_threshold=.006,matched='scramble local move vectors within bearing/degree bins',cores=2)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    shear.native(D)
    P=[];refs=[]
    for path in SRC:
        n,raw=list(groups(args.source_root/path))[0];assert n==N
        v=routes(n,raw);assert all(x['side']for x in v.values())
        P.append(center(np.array(raw,float)))
        refs.append(dict(path=path,sha256=hashlib.sha256((args.source_root/path).read_bytes()).hexdigest(),routes=v))
    jobs=[(i,tr,p)for i,p in enumerate(P)for tr in range(len(RMS))]
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(one,jobs))
    d=dict(spec=spec,source=refs,analytic_gradient_error=gradient_check(),runs=[])
    for i,tr,r in R:
        U=[]
        for x,q,L in r:
            if q is not None:
                v=exact(q,L,D,f'seed{i}_{tr}_{x["arm"]}')
                x['witness']=v;x['verified_target']=bool(v['side'] is not None and v['side']<10.)
                x['final_participation']=participation(P[i],q)
            else:x['verified_target']=False
            U.append(x)
        d['runs'].append(dict(seed=i,trial=tr,arms=U))
    (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
