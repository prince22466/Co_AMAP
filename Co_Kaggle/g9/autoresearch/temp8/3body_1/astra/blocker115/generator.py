"""Only the deep-fan row generator used in this experiment; no external coordinates."""
import sys,json,itertools
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pilot import half,margin
from refit import checks
PITCH=1.000012
L=10.98
EPS=3e-6
cases2={'left15':((15.,-32.),(.35,.68))}
def bankfan(B,base,sigma,flex):
 r=[];
 for j in range(-12,13):
  opts=[];meta=[]
  # Cartesian state set lives on each row independently. Easing a crowded end no longer shifts every row of its bank.
  vars=[(0.,0.)]+([(-.18,0.),(.18,0.),(-.1,-3.),(.1,3.),(-.1,3.),(.1,-3.)] if flex else [])
  if flex=='deep':vars=[(0.,0.),(-.44,0.),(.44,0.),(-.31,-7.),(.31,7.),(-.31,7.),(.31,-7.),(0.,-5.),(0.,5.)]
  for dl,alpha in vars:
   a=np.deg2rad(base);e=np.array([np.cos(a),np.sin(a)]);f=np.array([-np.sin(a),np.cos(a)])
   xy=np.full(2,L/2)+((j+sigma)*PITCH+dl)*f
   ang=np.deg2rad(base+alpha);u=np.array([np.cos(ang),np.sin(ang)]);h=half(ang)+EPS
   lo=-30.;hi=30.
   for d in (0,1):
    if abs(u[d])<1e-10:
     if xy[d]<h or xy[d]>L-h:lo=1;hi=-1;break
    else:
     m,M=sorted([(h-xy[d])/u[d],(L-h-xy[d])/u[d]]);lo=max(lo,m);hi=min(hi,M)
   if lo>hi:continue
   for ph in [0.,.48]:
    m=int(np.floor((hi-lo-ph)/PITCH))+1
    if m<=0:continue
    t=lo+ph+np.arange(m)*PITCH if not B else hi-ph-np.arange(m)*PITCH
    opts.append(np.c_[xy+t[:,None]*u,np.full(m,ang)]);meta.append([dl,alpha,ph])
  if opts:r.append((B,j,opts,meta))
 return r
