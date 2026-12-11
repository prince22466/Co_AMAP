import functools,itertools,math,json
import numpy as np
from pathlib import Path
from control import verify,guillotine,blocks
def search(P,L):
 # Only rectangle types, no input positions. Exact cover grid search for a full
 # integer dissection. Quarter turns, placement, and rectangle ownership are free.
 N=len(P);A=(1<<(L*L))-1;bank=[]
 for i,(w,h)in enumerate(P):
  for u,v in set([(w,h),(h,w)]):
   for y in range(L-v+1):
    for x in range(L-u+1):
     occ=sum(1<<(L*j+k)for j in range(y,y+v)for k in range(x,x+u));bank.append((i,x,y,u,v,occ))
 pools=[[z for z in bank if z[-1]>>k&1]for k in range(L*L)];tested=0
 def solve(I,B,placed=()):
  nonlocal tested;tested+=1
  if I==0:return () if B==A and not blocks([v[1:]for v in placed]) else None
  opts=[ [z for z in pools[k]if I>>z[0]&1 and not (z[-1]&B)]for k in range(L*L)if not(B>>k&1)]
  if not opts:return
  for i,x,y,w,h,occ in min(opts,key=len):
   t=solve(I^(1<<i),B|occ,placed+((i,x,y,w,h),))
   if t is not None:return ((i,x,y,w,h),)+t
  return
 r=solve((1<<N)-1,0);assert r is not None;return sorted(r),tested
def mixed(P,placement,scale=3):
 sets=[[],[]];out=[];weights=[]
 for i,x,y,w,h in placement:
  u,v=P[i];W=u*scale;H=v*scale;z=[];flags=[]
  for j in range(W):
   for k in range(H):
    if i in (0,5) and j<3 and k<3:continue
    z.append([j+.5,k+.5,0.])
  if i in (0,5):
   # Both are full actual mixed-bearing modules; three distinct orientations.
   d=(1+1/math.sqrt(2))/2*1.000002;ang=(.05 if i==0 else -.035);C=np.array([[-d,-d,0],[d,-d,0],[d,d,0],[-d,d,0],[0,0,np.pi/4]]);zz=(C[:,0]+1j*C[:,1])*np.exp(1j*ang);C=np.c_[1.5+zz.real,1.5+zz.imag,C[:,2]+ang];z.extend(C.tolist())
  z=np.asarray(z);weights.append(len(z))
  if (u,v)!=(w,h):z=np.c_[H-z[:,1],z[:,0],z[:,2]+math.pi/2]
  z[:,:2]+=np.array([x,y])*scale;out.extend(z.tolist())
 q=np.asarray(out);q[:,:2]*=1.0000006;return q,weights
def main():
 d=json.load(open('fixture.json'));P=[a[2:]for a in d['rooms']];r,tested=search(P,d['L']);q,w=mixed(P,r);s,_=guillotine(P,d['L'],d['L'],w);np.savetxt('control433.csv',q,delimiter=',',fmt='%.17g',header='x,y,angle',comments='');return dict(placement_from_sizes_only=r,visited=tested,area=len(q),weights=w,best_weighted_guillotine=s,proper_rectangular_subunions=blocks([t[1:]for t in r]))
if __name__=='__main__':print(json.dumps(main()))
