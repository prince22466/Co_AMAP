"""Conservative analytic disk entrance and unreachable area cap; independent seam crossing audit."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from .ports import rotor,rotate,collect_port
from ..ultra_fans.fans import clip
from ..ultra_transfer.n74.audit import check
from ..insert_configuration import fixed_vertices
def d2core(X,core):
 ans=np.full(len(X),np.inf)
 for v in core:
  c,s=np.cos(v[2]),np.sin(v[2]);U=np.array([[c,-s],[s,c]])
  W=(X-v[:2])@U
  D=np.linalg.norm(np.maximum(abs(W)-.5,0),axis=1)
  np.minimum(ans,D,out=ans)
 return ans
def portals(core,L,A):
 out=[]
 for r in range(4):
  P=rotate(core,L,-r);V=collect_port(P,L,A,.5,L/2);keep=[]
  for a,b in V['segments']:
   # Remove clipped interval endpoints that are wholly inside a forbidden disk tube.
   m=(a+b)/2
   gap=d2core(np.array([[A,m]]),P)[0]
   if gap+(b-a)/2+1e-8>=.5:keep.append((a,b))
  n=0;x=-1.
  for a,b in keep:
   x=max(x,a)
   while x<=b+1e-8:n+=1;x+=1
  out.append(dict(conservative_segments=keep,centerline_count_upper=n))
 return out
def area(L,core,delta):
 g=math.ceil(L/delta);h=L/g;r=math.sqrt(.5)*h;a=(np.arange(g)+.5)*h
 X,Y=np.meshgrid(a,a);C=np.column_stack((X.ravel(),Y.ravel()));D=d2core(C,core);pad=3e-8
 # Every possible center lies in one remaining cell. Strict tests discard only certified-impossible cells.
 p=(D+r+pad>=.5)&np.all((C+h/2>=.5-pad)&(C-h/2<=L-.5+pad),axis=1)
 if any(p):
  reach=distance_transform_edt((~p).reshape(g,g),sampling=(h,h)).reshape(-1)
  dead=(reach-2*r>math.sqrt(.5)+pad)
 else:dead=np.ones(len(D),bool)
 cell_outside_protected=(D-r>pad)
 loss=np.count_nonzero(dead&cell_outside_protected)*h*h
 effective=L*L-len(core)-loss
 return dict(pitch=h,grid_cells=g*g,unreachable_free_area_lower=float(loss),usable_free_area_upper=float(effective),total_floor_upper=len(core)+math.floor(effective+1e-7))
def cross_seams(rows,m,L,t):
 P=np.array(rows,float)
 F=fixed_vertices(P)
 c,s=math.cos(t),math.sin(t);Z=np.array([[c,-s],[s,c]]);h=L/(2*(c+s))
 out=[]
 for i,p in enumerate(F):
  R=[np.array(t) for t in (p-L/2)@Z]
  for d,x in [([1.,0.],h),([-1.,0.],h),([0.,1.],h),([0.,-1.],h)]:
   if not R:break
   R=clip(R,np.array(d),x)
  area=abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(R,R[1:]+R[:1])))/2 if len(R)>=3 else 0
  if i>=m and 1e-7<area<1-1e-7:out.append(i)
 return out
def main():
 a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('out',type=Path);p=a.parse_args();blob=p.input.read_bytes();data=json.loads(blob);out=[]
 for r in data:
  L=r['L'];t=math.radians(r['theta']);m=r['m'];P,Q=rotor(L,m,t,r['row_shift'],{tuple(x) for x in r['notches']})
  d=dict(L=L,theta=r['theta'],row_shift=r['row_shift'],notches=r['notches'],fixed_core_width=float(np.ptp(fixed_vertices(P),axis=(0,1)).max()),portals=portals(P,L,r['A']),
        area_tests=[area(L,P,h) for h in [1/12,1/24]],match={})
  for mode,w in r['arms'].items():
   assert w.get('polished_witness'),(r,mode)
   p1=check(w['raw']);p2=check(w['polished_witness'])
   assert p2['sides']==[float(x) for x in w['polished_sides']]
   d['match'][mode]=dict(raw=p1,polished=p2,actual_crossings=cross_seams(w['raw'],len(P),L,t),own_n_S13=w['S13_side'],fixed_core_already_wider_than_own_n_S13=d['fixed_core_width']>w['S13_side']+1e-8)
  out.append(d)
 assert any(len(q['match']['open']['actual_crossings'])==4 and q['L']<3 for q in out)
 ans=dict(input_sha256=hashlib.sha256(blob).hexdigest(),cases=out)
 p.out.write_text(json.dumps(ans,indent=2))
 print('coverage',len(out),'max inaccessible by box',[(L,max(x['area_tests'][-1]['unreachable_free_area_lower'] for x in out if x['L']==L)) for L in sorted({x['L'] for x in out})])
if __name__=='__main__':main()
