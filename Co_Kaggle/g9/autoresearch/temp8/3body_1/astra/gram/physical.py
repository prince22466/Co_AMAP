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

def arcs(lanes):
 return [(ax,i,j)for ax,ls in enumerate(lanes)for ids in ls for i,j in zip(ids,ids[1:])]

def finish(q,lanes=None,cap=8):
 n=len(q);i,j=np.triu_indices(n,1);d=q[j,:2]-q[i,:2];a,b=q[i,2],q[j,2];u=np.concatenate((rays(a),rays(b)),axis=1);dot=np.einsum('ijk,ik->ij',u,d);k=np.argmax(abs(dot),axis=1);kk=np.arange(len(i));v=u[kk,k]*np.where(dot[kk,k]>=0,1,-1)[:,None];r=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)));h,b=geom(q);rows=np.arange(len(i));idx=np.r_[np.repeat(rows,4),np.repeat(len(i)+np.arange(2*n),2)];jx=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.arange(2*n),np.full(2*n,2*n)].ravel()]
 vx=np.r_[np.c_[v,-v].ravel(),np.tile([1,-1],2*n)];rhs=np.r_[-r-3e-7,-np.repeat(h,2)-3e-7]
 for ax,i1,j1 in arcs(lanes or []):
  ix=len(rhs);idx=np.r_[idx,ix,ix];jx=np.r_[jx,2*i1+ax,2*j1+ax];vx=np.r_[vx,1,-1];rhs=np.r_[rhs,-b[i1]-b[j1]-3e-7]
 M=coo_matrix((vx,(idx,jx)),shape=(len(rhs),2*n+1)).tocsr();lb=np.maximum(np.repeat(h,2)+3e-7,q[:,:2].ravel()-1.3);ub=q[:,:2].ravel()+1.3
 if (lb>ub).any():return
 z=linprog(np.r_[np.zeros(2*n),1],A_ub=M,b_ub=rhs,bounds=[*zip(lb,ub),(0,cap)],method='highs',options={'primal_feasibility_tolerance':1e-9})
 if z.success:return z.fun,np.c_[z.x[:-1].reshape(n,2),q[:,2]]
