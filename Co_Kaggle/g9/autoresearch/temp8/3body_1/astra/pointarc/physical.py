import sys,math,random,itertools,json,copy

from pathlib import Path

import numpy as np

from scipy.optimize import linprog,minimize

from scipy.sparse import coo_matrix

def geom(q,qmin=1.):
 a=q[:,2];c=np.abs(np.cos(a));s=np.abs(np.sin(a));h=(c+s)/2;b=h-qmin*c*s;return h,b

def rays(a):return np.stack((np.c_[np.cos(a),np.sin(a)],np.c_[-np.sin(a),np.cos(a)]),axis=1)

def arcs(lanes):
 return [(ax,i,j)for ax,ls in enumerate(lanes)for ids in ls for i,j in zip(ids,ids[1:])]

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
