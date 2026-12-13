"""Common cold starts and signed separation objective for true unit square polygons."""
import csv,math,json,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog
from scipy.sparse import coo_matrix
def cold(n,L,rng):
 pts=rng.uniform(.55,L-.55,(150*n,2));chosen=[int(rng.integers(len(pts)))];d=np.ones(len(pts))*999
 for _ in range(1,n):d=np.minimum(d,((pts-pts[chosen[-1]])**2).sum(1));chosen.append(int(np.argmax(d+rng.uniform(0,.15,len(d)))))
 return np.c_[pts[chosen],rng.uniform(-.72,.72,n)]
def comps(q,l):
 n=len(q);i,j=np.triu_indices(n,1);a,b=q[i,2],q[j,2];d=q[j,:2]-q[i,:2];h0=np.c_[np.cos(a),np.sin(a)];h1=np.c_[np.cos(b),np.sin(b)];ax=np.stack([h0,np.c_[-h0[:,1],h0[:,0]],h1,np.c_[-h1[:,1],h1[:,0]]],axis=1);k=np.arange(len(i));dot=np.einsum('ijk,ik->ij',ax,d);c,s=np.cos(a-b),np.sin(a-b);v=abs(c)+abs(s);rad=.5*np.c_[l[i]+l[j]*v,l[i]+l[j]*v,l[j]+l[i]*v,l[j]+l[i]*v];gap=abs(dot)-rad;aix=np.argmax(gap,axis=1);u=ax[k,aix]*np.where(dot[k,aix]>=0,1,-1)[:,None];h=.5*l*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])));return i,j,d,k,c,s,u,aix,gap[k,aix],rad[k,aix],h
def cost(q,l,L,G=True):
 i,j,d,k,c,s,u,kx,gap,rad,h=comps(q,l);emin=np.maximum(3e-6-gap,0);a=q[:,2];ca,sa=np.cos(a),np.sin(a);hp=.5*l*(np.sign(sa)*ca-np.sign(ca)*sa);low=np.maximum(2e-6+h[:,None]-q[:,:2],0);high=np.maximum(2e-6+h[:,None]+q[:,:2]-L,0);val=emin@emin+np.sum(low**2+high**2)
 if not G:return val
 g=np.zeros_like(q);np.add.at(g[:,:2],i,2*emin[:,None]*u);np.add.at(g[:,:2],j,-2*emin[:,None]*u);der=.5*np.where(kx<2,l[j],l[i])*(np.sign(s)*c-np.sign(c)*s);dd=np.einsum('ij,ij->i',d,np.c_[-u[:,1],u[:,0]]);np.add.at(g[:,2],i,2*emin*(der-np.where(kx<2,dd,0)));np.add.at(g[:,2],j,2*emin*(-der-np.where(kx>=2,dd,0)));g[:,:2]+=2*(high-low);g[:,2]+=2*((low+high).sum(1))*hp;return val,g.ravel()
