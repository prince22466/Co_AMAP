"""Five solid macro islands and four symmetry-related channels; no donor coordinates."""
import math, json, itertools, sys, pathlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp,Bounds,LinearConstraint
from refit import checks
P=1.0000008; EPS=1e-6
def geom(a,k,L):
 c=L/2; one=np.arange(a)*P+.5+EPS
 xy=np.array([(x,y,0) for x in one for y in one])
 blocks=[]
 for _ in range(4):
  blocks.extend(xy);xy=np.c_[L-xy[:,1],xy[:,0],xy[:,2]]
 u=(np.arange(k)-(k-1)/2)*P
 blocks.extend((c+(i-j)/math.sqrt(2),c+(i+j)/math.sqrt(2),math.pi/4) for i in u for j in u)
 return np.array(blocks)
def matrix(x,y):
 # SAT separation for all geometric pairs, positive is disjoint
 A,B=x[:,2,None],y[:,2][None,:]; DX=x[:,0,None]-y[:,0]; DY=x[:,1,None]-y[:,1]
 res=np.full(DX.shape,-np.inf)
 for v in [A,A+np.pi/2,B,B+np.pi/2]:
  rad=(abs(np.cos(A-v))+abs(np.sin(A-v))+abs(np.cos(B-v))+abs(np.sin(B-v)))/2
  res=np.maximum(res,abs(DX*np.cos(v)+DY*np.sin(v))-rad)
 return res
