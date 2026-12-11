"""Static masks: physical empty area and overlap of two distance bands in the unchanged donor only."""
import sys,json,numpy as np
from pathlib import Path
from scipy.ndimage import distance_transform_edt
import prepare as m
def measure(src):
 p,_=m.read(src);m.measure(p);h=m.half(p[:,2]);lo=(p[:,:2]-h[:,None]).min(0);hi=(p[:,:2]+h[:,None]).max(0);out=[]
 for n in [849,1698]:
  s=(hi-lo)/n;x=lo[0]+(np.arange(n)+.5)*s[0];y=lo[1]+(np.arange(n)+.5)*s[1];r=np.zeros((n,n),np.uint8)
  for i,(cx,cy,a) in enumerate(p):
   ix=np.where(abs(x-cx)<.71)[0];iy=np.where(abs(y-cy)<.71)[0];X=x[ix][None,:]-cx;Y=y[iy][:,None]-cy;c=np.cos(a);t=np.sin(a);inside=(abs(c*X+t*Y)<.5)&(abs(-t*X+c*Y)<.5)
   r[np.ix_(iy,ix)]|=np.uint8(1+m.g[i])*inside
  d1=distance_transform_edt(r!=1,sampling=s[::-1]);d2=distance_transform_edt(r!=2,sampling=s[::-1])
  out.append(dict(n=n,pixel_width=s.tolist(),sampled_blank=float(np.count_nonzero(r==0)*np.prod(s)),band_area={str(w):float(np.count_nonzero((r==0)&(d1<=w)&(d2<=w))*np.prod(s)) for w in [.25,.5,.75,1,1.5,2]}))
 return dict(analytic_donor_bbox_free=float(np.prod(hi-lo)-273),binning='pixel-center classification, EDT to occupied pixel centers in each grain; diagnostic, not geometric upper/lower bounds',mask_samples=out)
if __name__=='__main__':print(json.dumps(measure(Path(sys.argv[1])),indent=2))
