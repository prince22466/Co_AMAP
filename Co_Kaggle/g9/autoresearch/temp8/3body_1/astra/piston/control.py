"""Linear swept AABB separating-axis certificate. Integer units = millitiles."""
from itertools import combinations
X=(501,1503,2505); Y=(501,1505); BOX=(3007,2007); W=390
def state(z):
 xa,xb,xc=X;lo,hi=Y
 return [(xa-500,z[0]-500,xa+500,z[0]+500),(xb-500,z[1]-500,xb+500,z[1]+500),(xc-500,lo-500,xc+500,lo+500),(xc-500,hi-500,xc+500,hi+500),(z[2]-W,0,z[2]+W,z[3])]
def margins(r,s):
 return (s[0]-r[2],r[0]-s[2],s[1]-r[3],r[1]-s[3])
def check():
 lo,hi=Y;left,mid,_=X
 zz=[(lo,lo,left,0),(hi,lo,left,1000),(hi,hi,545,1000),(hi,hi,mid,1000),(hi,hi,mid,0)]
 states=list(map(state,zz));d=99999
 for p,q in zip(states,states[1:]):
  for a,b in combinations(range(5),2):
   g=max(min(v,w)for v,w in zip(margins(p[a],p[b]),margins(q[a],q[b])));assert g>0;(d:=min(d,g))
  for r in p+q:assert min(r[:2])>=0 and r[2]<=BOX[0] and r[3]<=BOX[1]
 # The unchanged middle-bottom tile is forbidden after the sweep, but legal if tooth stays left.
 mbase=state(zz[0])[1];t=state(zz[3])[-1];st=state(zz[1])[-1]
 assert max(margins(mbase,t))<0<max(margins(mbase,st))
 return dict(units=1000,container=BOX,poses=zz,certified_motion_segments=len(zz)-1,min_pair_or_tooth_clearance=d,
     frozen_middle_tile_final_swept_gap=max(margins(mbase,t)),frozen_middle_tile_final_fixed_gap=max(margins(mbase,st)),retained_center_y_changes=[hi-lo,hi-lo])
if __name__=='__main__':print(check())
