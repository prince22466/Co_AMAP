"""k-1 resource (interval) schedules in x and y; no point set or geometry from an incumbent."""
import sys,math,random,itertools,json,copy
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,minimize
from scipy.sparse import coo_matrix
def geom(q,qmin=1.):
 a=q[:,2];c=np.abs(np.cos(a));s=np.abs(np.sin(a));h=(c+s)/2;b=h-qmin*c*s;return h,b
def rays(a):return np.stack((np.c_[np.cos(a),np.sin(a)],np.c_[-np.sin(a),np.cos(a)]),axis=1)
def start(n,L,seed):
 rng=np.random.default_rng(seed);v=rng.uniform(.55,L-.55,(150*n,2));chosen=[int(rng.integers(len(v)))];d=np.ones(len(v))*999
 for _ in range(1,n):d=np.minimum(d,((v-v[chosen[-1]])**2).sum(1));chosen.append(int(np.argmax(d+rng.uniform(0,.15,len(d)))))
 xy=v[chosen];a=rng.uniform(-.72,.72,n);q=np.c_[xy,a];h,_=geom(q);q[:,:2]=np.clip(q[:,:2],h[:,None],L-h[:,None]);return q
def band(a,order,h,b,L,return_xy=True):
 if not order:return np.empty(0)
 z=np.array(order);hoff=h[z]+2e-6;d=b[z][:-1]+b[z][1:]+2e-6;u=np.r_[0,np.cumsum(d)];lo=np.maximum.accumulate(hoff-u);hi=np.minimum.accumulate((L-hoff-u)[::-1])[::-1]
 if np.any(lo>hi):return None
 if not return_xy:return True
 # Bounded isotonic fit along a fixed order; only feasibility is claimed.
 w=a[z]-u;vs=[];ct=[]
 for t in w:
  vs.append(t);ct.append(1)
  while len(ct)>=2 and vs[-2]>vs[-1]:
   nn=ct[-1]+ct[-2];mu=(vs[-2]*ct[-2]+vs[-1]*ct[-1])/nn;vs[-2:]=[mu];ct[-2:]=[nn]
 return np.clip(np.repeat(vs,ct),lo,hi)+u
def make(q,L,seed):
 rng=np.random.default_rng(seed);K=math.ceil(L)-1;h,b=geom(q);selected=[]
 for ax in [0,1]:
  order=np.argsort(q[:,ax]+.08*rng.normal(size=len(q)));lanes=[[]for j in range(K)]
  for i in order:
   vals=[]
   for j,l in enumerate(lanes):
    ord1=sorted(l+[int(i)],key=lambda z:q[z,ax]);x=band(q[:,ax],ord1,h,b,L)
    if x is None:continue
    cost=np.sum((x-q[ord1,ax])**2)+.025*len(l)+rng.uniform(0,.014);vals.append((cost,j,ord1))
   if not vals:return None
   _,j,ord1=min(vals);lanes[j]=ord1
  selected.append(lanes)
 return selected
def project(q,L,lanes):
 h,b=geom(q);v=q.copy()
 for ax,ls in enumerate(lanes):
  for ids in ls:
   x=band(q[:,ax],ids,h,b,L)
   if x is None:return
   v[ids,ax]=x
 return v
def arcs(lanes):
 return [(ax,i,j)for ax,ls in enumerate(lanes)for ids in ls for i,j in zip(ids,ids[1:])]
def sat(q):
 i,j=np.triu_indices(len(q),1);d=q[j,:2]-q[i,:2];a,b=q[i,2],q[j,2];u=np.concatenate((rays(a),rays(b)),axis=1);dot=np.einsum('ijk,ik->ij',u,d);k=np.argmax(abs(dot),axis=1);harm=np.maximum(.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))+3e-7-abs(dot[np.arange(len(i)),k]),0);return float(harm@harm),i,j,harm
def variant(Q,ls,L,rng,back=True):
 # Exchange operation slots, move one job to a different resource, or reorder a resource.
 # These are nonlocal changes: all subsequent start times may change even if the jobs' preferred centers do not.
 rr=copy.deepcopy(ls);ax=int(rng.integers(2));lanes=rr[ax];act=[i for i,l in enumerate(lanes)if l];u,v=rng.choice(act,2,replace=False);uu=int(rng.integers(len(lanes[u])));vv=int(rng.integers(len(lanes[v])));mode=int(rng.integers(4))
 if mode==0:lanes[u][uu],lanes[v][vv]=lanes[v][vv],lanes[u][uu]
 elif mode==1:
  w=lanes[u].pop(uu);lanes[v].insert(vv,w)
 elif mode==2:
  w=lanes[u].pop(uu);lanes[u].insert(int(rng.integers(len(lanes[u])+1)),w)
 else:
  z=lanes[u][uu:];lanes[u][uu:]=lanes[v][vv:];lanes[v][vv:]=z
 return rr
def relax(q,L,lanes=None,iterations=160):
 n=len(q);i,j=np.triu_indices(n,1);orig=q.copy();ae=arcs(lanes) if lanes else [];ax,aa,bb=(np.array(ae,int).T if ae else (np.array([],int),)*3)
 def loss(z):
  p=z.reshape(n,3);d=p[j,:2]-p[i,:2];a,b=p[i,2],p[j,2];c1,s1=np.cos(a-b),np.sin(a-b);hr=.5*(1+abs(c1)+abs(s1));u=np.concatenate((rays(a),rays(b)),axis=1);dot=np.einsum('ijk,ik->ij',u,d);k=np.argmax(abs(dot),axis=1);kk=np.arange(len(i));di=dot[kk,k];nu=u[kk,k]*np.where(di>=0,1.,-1.)[:,None];e=np.maximum(hr+2e-6-abs(di),0);g=np.zeros_like(p);np.add.at(g[:,:2],i,2*e[:,None]*nu);np.add.at(g[:,:2],j,-2*e[:,None]*nu);dh=.5*(np.sign(s1)*c1-np.sign(c1)*s1);dd=np.einsum('ij,ij->i',d,np.c_[-nu[:,1],nu[:,0]]);np.add.at(g[:,2],i,2*e*(dh-np.where(k<2,dd,0)));np.add.at(g[:,2],j,2*e*(-dh-np.where(k>=2,dd,0)))
  a=p[:,2];c,s=np.cos(a),np.sin(a);h=.5*(abs(c)+abs(s));hp=.5*(np.sign(s)*c-np.sign(c)*s);low=np.maximum(2e-6+h[:,None]-p[:,:2],0);high=np.maximum(2e-6+h[:,None]+p[:,:2]-L,0);g[:,:2]+=2*(high-low);g[:,2]+=2*(low+high).sum(1)*hp
  val=e@e+np.sum(low**2+high**2)
  if ae:
   b=h-abs(c*s);bp=hp-np.sign(c*s)*(c*c-s*s);e2=np.maximum(b[aa]+b[bb]+3e-6-p[bb,ax]+p[aa,ax],0);w=2.5;val+=w*(e2@e2);np.add.at(g,(aa,ax),2*w*e2);np.add.at(g,(bb,ax),-2*w*e2);np.add.at(g[:,2],aa,2*w*e2*bp[aa]);np.add.at(g[:,2],bb,2*w*e2*bp[bb])
  return val+1e-10*np.sum((p-orig)**2),(g+2e-10*(p-orig)).ravel()
 z=minimize(loss,q.ravel(),jac=True,method='L-BFGS-B',bounds=[(x-b,x+b)for x,b in zip(q.ravel(),np.tile([1.3,1.3,.80],n))],options={'maxiter':iterations,'ftol':1e-14,'gtol':3e-9});return z.x.reshape(n,3)
def finish(q,lanes=None,cap=8):
 n=len(q);i,j=np.triu_indices(n,1);d=q[j,:2]-q[i,:2];a,b=q[i,2],q[j,2];u=np.concatenate((rays(a),rays(b)),axis=1);dot=np.einsum('ijk,ik->ij',u,d);k=np.argmax(abs(dot),axis=1);kk=np.arange(len(i));v=u[kk,k]*np.where(dot[kk,k]>=0,1,-1)[:,None];r=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)));h,b=geom(q);rows=np.arange(len(i));idx=np.r_[np.repeat(rows,4),np.repeat(len(i)+np.arange(2*n),2)];jx=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.arange(2*n),np.full(2*n,2*n)].ravel()]
 vx=np.r_[np.c_[v,-v].ravel(),np.tile([1,-1],2*n)];rhs=np.r_[-r-3e-7,-np.repeat(h,2)-3e-7]
 for ax,i1,j1 in arcs(lanes or []):
  ix=len(rhs);idx=np.r_[idx,ix,ix];jx=np.r_[jx,2*i1+ax,2*j1+ax];vx=np.r_[vx,1,-1];rhs=np.r_[rhs,-b[i1]-b[j1]-3e-7]
 M=coo_matrix((vx,(idx,jx)),shape=(len(rhs),2*n+1)).tocsr();lb=np.maximum(np.repeat(h,2)+3e-7,q[:,:2].ravel()-1.3);ub=q[:,:2].ravel()+1.3
 if (lb>ub).any():return
 z=linprog(np.r_[np.zeros(2*n),1],A_ub=M,b_ub=rhs,bounds=[*zip(lb,ub),(0,cap)],method='highs',options={'primal_feasibility_tolerance':1e-9})
 if z.success:return z.fun,np.c_[z.x[:-1].reshape(n,2),q[:,2]]
