"""Guarded finite net upper envelope for all centered-box insertions, independent of GEOS."""
import math,json,argparse,hashlib
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from .cooperative import pack_box,PIN
def probe(p,L,K=32,step=1/64):
 phases=(np.arange(K)+.0)*np.pi/(2*K)
 u=np.arange(0,L+step,step)
 X,Y=np.meshgrid(u,u);x=X.ravel();y=Y.ravel()
 coast=2*np.minimum.reduce([x,y,L-x,L-y]);best=-1;site=None
 for a in phases:
  c=float(np.cos(a));s=float(np.sin(a));ca=abs(c)+abs(s);upper=coast/ca
  for x0,y0,b in p:
   dx=x-x0;dy=y-y0
   vb=abs(float(np.cos(a-b)))+abs(float(np.sin(a-b)))
   cb=float(np.cos(b));sb=float(np.sin(b))
   u0=np.abs(dx*c+dy*s);u1=np.abs(dx*s-dy*c)
   u2=np.abs(dx*cb+dy*sb);u3=np.abs(dx*sb-dy*cb)
   barrier=np.maximum(2*np.maximum(u0,u1)-vb,(2*np.maximum(u2,u3)-1)/vb)
   np.minimum(upper,barrier,out=upper)
  idx=int(upper.argmax());z=float(upper[idx])
  if z>best:best=z;site=(float(x[idx]),float(y[idx]),float(a))
 hw=np.pi/(4*K);A=math.cos(hw)+math.sin(hw);slack=math.sqrt(2)*step
 # Numerical guard is orders larger than the scalar support error implied by normal IEEE doubles at this scale.
 guard=1e-8;bound=(best+slack+guard)*A
 return dict(K=K,step=step,grid_centers=len(x),finite_envelope=best,grid_maximizer=site,max_angle_error=hw,max_center_side_loss=slack,arithmetic_guard=guard,continuous_center_and_angle_upper=bound,any_full_insertion_requires_max_D_at_least=(1-bound)/2)
def control():
 p=np.array([(i,j,0.) for i in range(3) for j in range(3)],float);p=pack_box(p,3.78)
 d=probe(p,3.78,16,1/32);assert .34<d['finite_envelope']<=.39+1e-10
 assert .39<=d['continuous_center_and_angle_upper']<.5
 return d
def main():
 a=argparse.ArgumentParser();a.add_argument('output',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));z=a.parse_args()
 p=np.array(dict(groups(z.baseline))[29],float);L=5.995;res=probe(pack_box(p,L),L)
 data={'L':L,'s13_centered_donor':res,'analytic_frozen_block_control':control(),'geometric_envelope_is_exact_analytically_numeric_SAT_is_guarded_float':True}
 z.output.write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))
if __name__=='__main__':main()
