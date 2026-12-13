"""Interlocking hinged brushtiles; all positions/angles generated from discrete tilings, no donor coordinates."""
from pathlib import Path
import numpy as np
from scipy import sparse
import itertools,json,sys
from refit import checks
from pilot import center
PITCH=1.000001;PAD=2e-6
LOCAL=np.array([[-1.5,-.5],[-.5,-.5],[-.5,.5],[.5,.5]])*PITCH
def h(a):
 return .5*(abs(np.cos(a))+abs(np.sin(a)))
def dh(a):
 # Continuous support is nonsmooth at the tiling axes; use the 0 subgradient there.
 a=(a+np.pi/4)%(np.pi/2)-np.pi/4
 return np.where(abs(a)<1e-10,0.,.5*(-np.sin(a)+np.sign(a)*np.cos(a)))
def param(seed):
 kind,x,y,rot,flip=np.array(seed).T;k=np.choose(kind,[4,5,2])
 return k,flip,np.c_[x,y,rot*np.pi/2,np.zeros(len(k))]
def geom(k,flip,w):
 lens=np.minimum(k,4);g=np.repeat(np.arange(len(k)),lens);idx=np.concatenate([np.arange(n) for n in lens]);c=(idx>=2).astype(float);f=flip[g];a=w[g,2]+c*f*w[g,3];q=LOCAL[idx].copy();q[(idx==3)&(k[g]==5)]=np.array([-.5,1.5])*PITCH;ex=np.c_[np.cos(a),np.sin(a)];ey=np.c_[-np.sin(a),np.cos(a)]
 v=q[:,0,None]*ex+q[:,1,None]*ey*f[:,None];p=w[g,:2]+v;aa=(a+np.pi/4)%(np.pi/2)-np.pi/4
 return p,g,aa,np.c_[-v[:,1],v[:,0]],c*f
def overlaps(p,a,i,j):
 ang=np.c_[a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2];U=np.stack((np.cos(ang),np.sin(ang)),2);d=p[j]-p[i];pr=np.einsum('ijk,ik->ij',U,d);win=abs(pr).argmax(1);rr=np.arange(len(i));u=U[rr,win]*np.sign(pr[rr,win])[:,None]
 gap=abs(pr[rr,win])-.5-h(a[i]-a[j]);return gap,u,win,d
def lines(k,f,w):
 p=geom(k,f,w)[0];out=[]
 for dim in [0,1]:
  for key in range(8):
   ii=np.flatnonzero(abs(p[:,dim]-(.5+key))<.01)
   if len(ii)==8:out.append((dim,key,ii))
 return out
