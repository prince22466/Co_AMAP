"""Unpin all individual bearings. Only the aggregate section-angle budget receives a soft penalty."""
import numpy as np
from scipy.optimize import minimize
from pilot import center,half,margin
from refit import refit,checks
def dh(a):
 a=(a+np.pi/4)%(np.pi/2)-np.pi/4;return np.where(abs(a)<1e-10,0.,.5*(-np.sin(a)+np.sign(a)*np.cos(a)))
def aggbudget(a):
 a=(a+np.pi/4)%(np.pi/2)-np.pi/4;c=np.cos(a);s=abs(np.sin(a));q=8.98/9+1e-8
 return np.minimum(1/c,(s+c-q)/np.maximum(c*s,1e-13))
def one(p,L,it):
 p=center(p,L);n=len(p);i,j=np.triu_indices(n,1)
 # Per-axis step bounded by 0.9; any pair further than sqrt(2)*(1+1.8) cannot contact in this stage.
 keep=np.linalg.norm(p[j,:2]-p[i,:2],axis=1)<4.0;i,j=i[keep],j[keep]
 def cost(z):
  x=z.reshape(n,3);a=x[:,2];d=x[j,:2]-x[i,:2];aa=np.c_[a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2];U=np.stack([np.cos(aa),np.sin(aa)],2);pr=np.einsum('ijk,ik->ij',U,d);win=abs(pr).argmax(1);ii=np.arange(len(i));u=U[ii,win]*np.sign(pr[ii,win])[:,None]
  bad=np.maximum(0,.5+half(a[i]-a[j])+1e-6-abs(pr[ii,win]));v=-2*bad;inc=v[:,None]*u
  pg=np.stack([np.bincount(j,inc[:,t],minlength=n)-np.bincount(i,inc[:,t],minlength=n) for t in (0,1)],1)
  ag=np.bincount(np.where(win<2,i,j),v*(-u[:,1]*d[:,0]+u[:,0]*d[:,1]),minlength=n);dv=v*dh(a[i]-a[j]);ag+=np.bincount(j,dv,minlength=n)-np.bincount(i,dv,minlength=n)
  h=half(a[:,None]);lo=np.maximum(0,h-x[:,:2]+1e-6);hi=np.maximum(0,x[:,:2]+h-L+1e-6);pg+=2*(hi-lo)
  ag+=2*(hi+lo).sum(1)*dh(a);delta=max(0.,aggbudget(a).sum()-71.84+.04);eps=2e-6;ag+=.5*delta*(aggbudget(a+eps)-aggbudget(a-eps))/(2*eps)
  val=bad@bad+np.sum(lo**2+hi**2)+.25*delta**2+2e-6*np.sum((x-p)**2);return val,(np.c_[pg,ag]+4e-6*(x-p)).ravel()
 dx=np.tile([.9,.9,.72],n);r=minimize(cost,p.ravel(),jac=True,method='L-BFGS-B',bounds=list(zip(p.ravel()-dx,p.ravel()+dx)),options={'maxiter':it,'ftol':1e-13,'gtol':1e-9,'maxls':24})
 q=r.x.reshape(n,3);h=half(q[:,2,None]);return q,dict(it=int(r.nit),loss=float(r.fun),max_overlap=float(max(0,-margin(q[i],q[j]).min())),max_wall=float(max(0,(h-q[:,:2]).max(),(q[:,:2]+h-L).max())),angle_budget=float(aggbudget(q[:,2]).sum()))
def repair(p):
 q,r=one(p,9.28,400);q,s=one(q,8.98,500);out=dict(free_stages=[r,s],hard={});best=None
 for cap in [8.98,8.99999999,9.95,12.]:
  a=refit(center(q,cap),cap,1.4,clearance=1.5e-6);ck=None
  if a is not None:
   ck=checks(a[1]);ok=all(t['reason']=='ok' for t in ck.values())
   if ok and (best is None or float(ck['decimal']['side'])<best[0]):best=(float(ck['decimal']['side']),a[1])
  out['hard'][str(cap)]=ck
 return q,out,best
