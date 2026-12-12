"""Small free-bearing triangular chamber fit after exact directional screening."""
import argparse, itertools as it, math,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog
from .fans import panel,modpoly,merge,EPS
from ..ultra_transfer.experiment import routes
from ..ultra_transfer.score import polish

class Triangle:
 def __init__(self,n,A,B):
  self.A,self.B=A,B;self.i,self.j=np.triu_indices(n,1)
  q=np.array([1/A,1/B]);m=np.linalg.norm(q);self.normals=np.array([[-1.,0.],[0.,-1.],q/m]);self.lims=np.array([0.,0.,1/m])
 def info(self,p,sizes,grad):
  n=len(p);i,j=self.i,self.j;q=p[:,:2];a=p[:,2];c,s=np.cos(a),np.sin(a);u=np.stack((c,s),axis=1);v=np.stack((-s,c),axis=1)
  x=u@self.normals.T;y=v@self.normals.T
  wall=np.maximum(0,q@self.normals.T+.5*sizes[:,None]*(abs(x)+abs(y))-self.lims+2e-8)
  D=q[j]-q[i];cos,sin=np.cos(a[j]-a[i]),np.sin(a[j]-a[i]);h=abs(cos)+abs(sin)
  X=np.stack((u[i],v[i],u[j],v[j]),axis=1)
  proj=np.einsum('nk,nak->na',D,X);p0=.5*(sizes[i]+sizes[j]*h);p1=.5*(sizes[j]+sizes[i]*h)
  margins=abs(proj)-np.stack((p0,p0,p1,p1),axis=1);key=np.argmax(margins,axis=1);ids=np.arange(len(key))
  pen=np.maximum(0,2e-8-margins[ids,key]);signed=proj[ids,key];axis=X[ids,key]*np.sign(signed)[:,None]
  if not grad:return wall,pen,axis,u,v
  r=2*pen;dxy=r[:,None]*axis
  W=2*wall
  z=np.column_stack((W@self.normals,np.sum(W*(.5*sizes[:,None]*(np.sign(x)*y-np.sign(y)*x)),axis=1)))
  for k in range(2):z[:,k]+=np.bincount(i,weights=dxy[:,k],minlength=n)-np.bincount(j,weights=dxy[:,k],minlength=n)
  dh=-sin*np.sign(cos)+cos*np.sign(sin)
  D1=np.stack((v[i],-u[i],v[j],-u[j]),axis=1)[ids,key]
  ang=-r*np.sign(signed)*np.einsum('nk,nk->n',D,D1);rel=.5*r*dh*np.where(key<2,sizes[j],sizes[i])
  z[:,2]+=np.bincount(i,weights=-rel+np.where(key<2,ang,0),minlength=n)+np.bincount(j,weights=rel+np.where(key>=2,ang,0),minlength=n)
  return float(np.sum(wall*wall)+np.dot(pen,pen)),z.ravel()
 def fit(self,p,s,T):
  r=minimize(lambda q:self.info(q.reshape(-1,3),s,True),np.asarray(p).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=T,ftol=1e-18,gtol=4e-10,maxls=40))
  q=r.x.reshape(-1,3);w,p,*_=self.info(q,s,False)
  return q,max(np.max(w),np.max(p))
 def repair(self,s):
  n=len(s);w,p,Q,u,v=self.info(s,np.ones(n),False)
  A=[];B=[];sl=2e-8
  for k,(i,j) in enumerate(zip(self.i,self.j)):
   d=np.zeros(2*n+1);d[2*i:2*i+2]=Q[k];d[2*j:2*j+2]=-Q[k];A.append(d)
   h=.5*(abs(Q[k]@u[i])+abs(Q[k]@v[i])+abs(Q[k]@u[j])+abs(Q[k]@v[j]));B.append(-h-sl)
  for i in range(n):
   for j,q in enumerate(self.normals):
    d=np.zeros(2*n+1);d[2*i:2*i+2]=q;d[-1]=-1.;A.append(d)
    h=.5*(abs(q@u[i])+abs(q@v[i]));B.append(self.lims[j]-h-sl)
  o=np.zeros(2*n+1);o[-1]=1.
  val=linprog(o,A_ub=A,b_ub=B,bounds=[(None,None)]*len(o),method='highs',options={'primal_feasibility_tolerance':1e-9})
  if not val.success:return None,None
  x=np.column_stack((val.x[:-1].reshape(-1,2),s[:,2]));return x,float(val.fun)
def init(ps,A,B,rng,n):
 p=np.asarray(ps).copy();alpha=rng.uniform(-.12,.12);p[:,2]+=alpha
 p[:,:2]+=rng.normal(0,.028,p[:,:2].shape)
 for _ in range(n-len(ps)):
  samples=rng.dirichlet([1.5,1.5,1.8],size=720)
  X=samples[:,:2]*[A,B]
  ds=np.linalg.norm(X[:,None,:]-p[None,:,:2],axis=2).min(axis=1)
  w=np.minimum.reduce([X[:,0],X[:,1],(1-samples[:,:2].sum(axis=1))/math.hypot(1/A,1/B)])
  key=np.argmax(np.minimum(ds/2,w)+rng.normal(0,.013,len(X)))
  p=np.vstack((p,[*X[key],rng.uniform(0,np.pi/2)]))
 return p
def run(A,B,n,seed):
 bank=panel(modpoly(A,B)[0],np.arange(24)*np.pi/48);P=bank[0][1]
 r=np.random.default_rng(seed);f=Triangle(n,A,B);u=init(P,A,B,r,n);n0=len(P)
 vals=[];q=u.copy()
 for s in [.62,.78,.9,1.]:
  sizes=np.r_[np.ones(n0),np.repeat(s,n-n0)]
  q,e=f.fit(q,sizes,375);vals.append(float(e))
 w,lp=f.repair(q)
 if w is None or lp>0:return dict(n=n,seed=seed,peak_per_stage=vals,min_wall_slack_required=lp)
 pts=merge(A+B,A,B,[w.tolist()]*4)
 rows=[tuple(repr(float(t)) for t in a) for a in pts];v=routes(rows)
 if not all(v):return dict(n=n,seed=seed,peak_per_stage=vals,min_wall_slack_required=lp,rejected=v)
 best,pol=polish(np.asarray(pts));q=routes(pol) if pol is not None else None
 return dict(n=n,seed=seed,peak_per_stage=vals,min_wall_slack_required=lp,n_full=len(pts),raw_routes=v,raw=rows,polished=best,polished_routes=q,polished_witness=pol)
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);z=a.parse_args();out=[]
 for A,B in [(6.905,6.075),(6.49,6.49)]:
  for n,s in it.product([17,18,19],range(7)):
   result=run(A,B,n,400+s);out.append(dict(A=A,B=B,**result))
   z.out.write_text(json.dumps(out,indent=2))
   print(A,B,n,s,result.get('n_full'),result.get('min_wall_slack_required'),flush=True)
if __name__=='__main__':main()
