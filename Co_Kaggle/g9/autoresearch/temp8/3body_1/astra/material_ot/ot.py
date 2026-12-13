"""One-to-one physical material transport + per-body rigid Procrustes on a box with void."""
import os,math
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment,minimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.optimize import linprog
def rays(a):return np.stack((np.c_[np.cos(a),np.sin(a)],np.c_[-np.sin(a),np.cos(a)]),axis=1)
def sides(p):
 w=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])));return (p[:,:2]+w[:,None]).max(0)-(p[:,:2]-w[:,None]).min(0)
def rigid(p,loc):
 co,si=np.cos(p[:,2,None]),np.sin(p[:,2,None]);return p[:,None,:2]+np.stack([co*loc[None,:,0]-si*loc[None,:,1],si*loc[None,:,0]+co*loc[None,:,1]],axis=-1)
def sat(q):
 n=len(q);i,j=np.triu_indices(n,1);a,b=q[i,2],q[j,2];d=q[i,:2]-q[j,:2];h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)));u=np.concatenate((rays(a),rays(b)),axis=1);marg=np.max(abs(np.einsum('ijk,ik->ij',u,d)),1)-h
 return float(max(0.,-np.min(marg,initial=0.))),int(np.sum(marg<-1e-8)),float(np.sum(np.maximum(0,-marg)**2))
def wall(p,L):
 w=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])));return float(np.max(np.r_[w[:,None]-p[:,:2],p[:,:2]+w[:,None]-L]).clip(0))
def start(n,L,seed):
 rng=np.random.default_rng(seed);# Start from spatially spread IID proposals, no input reference positions.
 center=rng.uniform(.6,L-.6,size=(160*n,2));chosen=[int(rng.integers(len(center)))];free=np.ones(len(center))*1e5
 for _ in range(1,n):free=np.minimum(free,np.sum((center-center[chosen[-1]])**2,axis=1));chosen.append(int(np.argmax(free+rng.uniform(0,.15,size=len(free)))))
 a=rng.uniform(-np.pi/4,np.pi/4,n);q=np.c_[center[chosen],a];h=.5*(abs(np.cos(a))+abs(np.sin(a)));q[:,:2]=np.clip(q[:,:2],h[:,None],L-h[:,None]);return q
def sample(k,L,phase,seed,dither=.0):
 rng=np.random.default_rng(seed+phase*919);ii=np.arange(k);I,J=np.meshgrid(ii,ii,indexing='ij')
 # Stratified source quadrature: one equal-area representative per material cell; 
 # destination has same spacing over the box and any unused sites stay empty.
 local=np.stack([I.ravel(),J.ravel()],1);local=(local+.5+dither*rng.uniform(-.45,.45,local.shape))/k-.5
 shift=rng.uniform(.02,.98,2);X,Y=np.meshgrid((np.arange(math.ceil(L*k))+shift[0])/k,(np.arange(math.ceil(L*k))+shift[1])/k,indexing='ij');P=np.c_[X.ravel(),Y.ravel()];P=P[(P<L).all(1)]
 return local,P
def align(y,loc,L):
 # Exact unconstrained 2d orthogonal Procrustes for each labeled rigid square,
 # then short bounded wall-angle comparison + center clip. No square deforms.
 o=loc.mean(0);u=loc-o;mid=y.mean(1);v=y-mid[:,None,:]
 dot=(v[:,:,0]*u[None,:,0]+v[:,:,1]*u[None,:,1]).sum(1);cross=(v[:,:,1]*u[None,:,0]-v[:,:,0]*u[None,:,1]).sum(1)
 a=np.arctan2(cross,dot);best=np.full(len(y),np.inf);out=np.empty((len(y),3))
 for z in [a,a-.03,a+.03,a-.10,a+.10]:
  c,s=np.cos(z),np.sin(z);r=.5*(abs(c)+abs(s));center=mid-np.c_[c*o[0]-s*o[1],s*o[0]+c*o[1]];cxy=np.clip(center,r[:,None]+1e-7,L-r[:,None]-1e-7);error=(((cxy-center)**2).sum(1)*len(loc)-2*(dot*c+cross*s));win=error<best
  out[win]=np.c_[cxy,z][win];best[win]=error[win]
 return out
def ot(p,L,seed=1,inject=True,schedule=(3,3,4,4,5),steps=8,alpha=.72,dither=.65):
 q=p.copy();hist=[];rng=np.random.default_rng(seed);best=(1e10,None)
 for ib,k in enumerate(schedule):
  loc,bed=sample(k,L,ib,seed,dither)
  if len(bed)<len(q)*len(loc):
   # Cycle deterministic phase until enough distinct quadrature slots exist.
   for ix in range(1,10):
    loc,bed=sample(k,L,ib+ix*61,seed,dither)
    if len(bed)>=len(q)*len(loc):break
  if len(bed)<len(q)*len(loc):raise ValueError('inadequate target quadrature')
  for it in range(steps):
   samples=rigid(q,loc);mapped=samples.reshape(-1,2)
   D=cdist(mapped,bed,'sqeuclidean')
   if inject:ii,jj=linear_sum_assignment(D);yy=bed[jj]
   else:jj=np.argmin(D,1);yy=bed[jj]
   d=np.mean(np.sum((mapped-yy)**2,axis=1));ref=align(yy.reshape(samples.shape),loc,L)
   q[:,:2]+=alpha*(ref[:,:2]-q[:,:2]);ang=(ref[:,2]-q[:,2]+np.pi)%(2*np.pi)-np.pi;q[:,2]+=alpha*ang
   h=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])));q[:,:2]=np.clip(q[:,:2],h[:,None]+1e-7,L-h[:,None]-1e-7)
   ov,ct,sm=sat(q)
   if sm<best[0]:best=(sm,q.copy())
  hist.append(dict(k=k,assigned=len(jj),unique=len(np.unique(jj)),transport_work=d,max_penetration=ov,pairs=ct,square_penetration=sm))
 return best[1],q,hist
def fixed(q,L,trust=.50,clr=2e-7):
 n=len(q);i,j=np.triu_indices(n,1);d=q[j,:2]-q[i,:2];a,b=q[i,2],q[j,2];r=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)));u=np.concatenate((rays(a),rays(b)),axis=1);dp=np.einsum('ijk,ik->ij',u,d);k=np.argmax(abs(dp),axis=1);v=u[np.arange(len(i)),k]*np.where(dp[np.arange(len(i)),k]>=0,1,-1)[:,None]
 rows=np.arange(len(i));h=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])));ix=np.r_[np.repeat(rows,4),np.repeat(len(i)+np.arange(2*n),2)];jx=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.arange(2*n),np.full(2*n,2*n)].ravel()]
 M=coo_matrix((np.r_[np.c_[v,-v].ravel(),np.tile([1,-1],2*n)],(ix,jx)),shape=(len(i)+2*n,2*n+1)).tocsr()
 x=q[:,:2].ravel();lb=np.maximum(np.maximum(0,x-trust),np.repeat(h,2)+clr);ub=x+trust
 if np.any(lb>ub):return
 res=linprog(np.r_[np.zeros(2*n),1],A_ub=M,b_ub=np.r_[-r-clr,-np.repeat(h,2)-clr],bounds=[*zip(lb,ub),(0,L)],method='highs',options={'primal_feasibility_tolerance':1e-9})
 if res.success:return np.c_[res.x[:-1].reshape(n,2),q[:,2]]
def repair(q,L,iterations=250):
 # Identical SAT cleanup for BOTH arms, NOT used as a legal signal without v20.
 n=len(q);i,j=np.triu_indices(n,1);x0=q.copy()
 def E(z):
  p=z.reshape(n,3);d=p[j,:2]-p[i,:2];a,b=p[i,2],p[j,2];u=np.concatenate((rays(a),rays(b)),axis=1);dot=np.einsum('ijk,ik->ij',u,d);j0=np.argmax(abs(dot),axis=1);id0=np.arange(len(i));d0=dot[id0,j0];nu=u[id0,j0];ca,sa=np.cos(a-b),np.sin(a-b);h=.5*(1+abs(ca)+abs(sa));marg=abs(d0)-h;harm=np.maximum(2e-6-marg,0);G=np.zeros_like(p);N=nu*np.where(d0>=0,1,-1)[:,None];gi=2*harm[:,None]*N;np.add.at(G[:,:2],i,gi);np.add.at(G[:,:2],j,-gi)
  dhda=.5*(-sa*np.sign(ca)+ca*np.sign(sa));trans=np.einsum('ij,ij->i',d,np.c_[-N[:,1],N[:,0]]);ai=np.where(j0<2,trans,0.)-dhda;aj=np.where(j0>=2,trans,0.)+dhda
  np.add.at(G[:,2],i,-2*harm*ai);np.add.at(G[:,2],j,-2*harm*aj)
  a=p[:,2];c,s=np.cos(a),np.sin(a);h=.5*(abs(c)+abs(s));dh=.5*(np.sign(s)*c-np.sign(c)*s);low=np.maximum(2e-6+h[:,None]-p[:,:2],0);high=np.maximum(2e-6+h[:,None]+p[:,:2]-L,0)
  G[:,:2]+=2*(high-low);G[:,2]+=2*(low+high).sum(1)*dh
  return harm@harm+(low**2+high**2).sum()+1e-9*((p-x0)**2).sum(),(G+2e-9*(p-x0)).ravel()
 r=minimize(E,q.ravel(),jac=True,method='L-BFGS-B',bounds=[(x-b,x+b)for x,b in zip(q.ravel(),np.tile([1.1,1.1,.65],len(q)))],options={'maxiter':iterations,'ftol':1e-14,'gtol':3e-9})
 return r.x.reshape(n,3)
