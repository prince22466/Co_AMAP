"""Traveling-wall calibration. No source or held-out layout read."""
import math,json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog
from scipy.sparse import coo_matrix
from base import cold,comps,cost
from control import check
ARMS=['none','fixed','moving'];SEEDS=range(2131,2143)
ADD=[.12,.18,.24,.24,.24,.17,.04,-.015];DEPTH=[0,.28,.68,.68,.68,.4,0,0];FRAC=[0,0,0,.50,1,1,1,1]
def tooth(q,X,dep,width=.78):
 # SAT for an axially aligned rectangular wall tooth and an arbitrary oriented square.
 x,y,a=q.T;s,c=np.sin(a),np.cos(a);sa,ca=abs(s),abs(c);h=(sa+ca)*.5;hp=(np.sign(s)*c-np.sign(c)*s)*.5
 dx=x-X;dy=y-dep/2;P=c*dx+s*dy;Q=-s*dx+c*dy
 G=np.stack([abs(dx)-width/2-h,abs(dy)-dep/2-h,abs(P)-.5-(width*ca+dep*sa)/2,abs(Q)-.5-(width*sa+dep*ca)/2],axis=1);k=np.argmax(G,axis=1);v=np.maximum(3e-6-G[np.arange(len(q)),k],0);g=np.zeros_like(q)
 deriv=[(np.sign(dx),np.zeros_like(x),-hp),(np.zeros_like(x),np.sign(dy),-hp),(np.sign(P)*c,np.sign(P)*s,np.sign(P)*Q+(width*np.sign(c)*s-dep*np.sign(s)*c)/2),(-np.sign(Q)*s,np.sign(Q)*c,-np.sign(Q)*P+(-width*np.sign(s)*c+dep*np.sign(c)*s)/2)]
 for z,(u,vv,w) in enumerate(deriv):
  m=k==z;g[m]=-2*v[m,None]*np.column_stack([u[m],vv[m],w[m]])
 return v@v,g.ravel()
def pack(q):
 l=np.ones(len(q));i,j,d,k,c,s,u,kx,gap,rad,h=comps(q,l);n=len(q);p=len(i);rows=np.arange(p)
 idx=np.r_[np.repeat(rows,4),np.repeat(p+np.arange(2*n),2)];jx=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.arange(2*n),np.full(2*n,2*n)].ravel()]
 vx=np.r_[np.c_[u,-u].ravel(),np.tile([1,-1],2*n)];rhs=np.r_[-rad-4e-7,-np.repeat(h,2)-4e-7];M=coo_matrix((vx,(idx,jx)),shape=(len(rhs),2*n+1)).tocsr()
 z=linprog(np.r_[np.zeros(2*n),1],A_ub=M,b_ub=rhs,bounds=[*(zip(np.repeat(h,2)+4e-7,[None]*(2*n))),(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-9})
 if z.success: return np.c_[z.x[:-1].reshape(n,2),q[:,2]]
 sc=np.max((rad+1e-6)/np.maximum(1e-15,rad+gap));return np.c_[q[:,:2]*max(1.,sc),q[:,2]]
def actions(L,seed,arm):
 for k,(b,d,f) in enumerate(zip(ADD,DEPTH,FRAC)):
  B=L+b;x=.78+(f if arm=='moving'else 0)*(B-1.56)
  if seed%2:x=B-x
  yield k,B,0 if arm=='none'else d,x
def run_one(n,L,seed,arm):
 q=cold(n,L,np.random.default_rng(seed));l=np.ones(n);trace=[];snap=None
 for k,B,d,x in actions(L,seed,arm):
  def fun(v):
   p=v.reshape(n,3);v1,g1=cost(p,l,B)
   if not d:return v1,g1
   v2,g2=tooth(p,x,d);return v1+v2,g1+g2
  N=155 if k==7 else 85;v=q.ravel();t=time.perf_counter();z=minimize(fun,v,jac=True,method='L-BFGS-B',bounds=[(p-vv,p+vv)for p,vv in zip(v,np.tile([1.3,1.3,.80],n))],options={'maxiter':N,'ftol':3e-15,'gtol':3e-8});q=z.x.reshape(n,3);trace.append([B,d,x,N,z.nfev,time.perf_counter()-t,float(z.fun)])
  if k==0:snap=q.copy()
 return pack(q),snap,trace
def save(f,q):np.savetxt(f,q,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
if __name__=='__main__':
 check()
 n=int(sys.argv[1]);L={11:3.98,18:4.98}[n];folder=Path('n%d'%n);folder.mkdir(exist_ok=True);data=[]
 for seed in SEEDS:
  for arm in ARMS:
   q,s,t=run_one(n,L,seed,arm);save(folder/f'{arm}_{seed}.csv',q);save(folder/f'initial_{seed}.csv',s);data.append(dict(arm=arm,seed=seed,stages=t))
  print(n,seed,flush=True)
 (folder/'traces.json').write_text(json.dumps(data))
