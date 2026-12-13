"""Matched downstream geometric compression; both arms use exactly the same algorithm and hyperparameters."""
import numpy as np,json
from pathlib import Path
from relax import relax
from refit import refit,checks
from pilot import center,half
from run import gate,line_info,global_info
def run():
 _,_,_,groups,_=gate();result={}
 for name in ['releasedNoRelease','releasedRelease']:
  p=np.loadtxt(name+'.csv',delimiter=',');ini=checks(p);trace=[]
  if not all(s['reason']=='ok' for s in ini.values()):raise ValueError(ini)
  # Center/shrink both coordinates, retaining the underlying relative positions and old-line breaks until the fit;
  # first nominal box is 8.26, then the actual scored target. Deliberately allow every tile to rotate/translate.
  for L,it in [(8.26,280),(7.98,480)]:
   h=half(p[:,2,None]);lo=(p[:,:2]-h).min(0);hi=(p[:,:2]+h).max(0);side=max(hi-lo);p=center(p,L);p[:,:2]=L/2+(p[:,:2]-L/2)*(L-.8)/(side-.8)
   p,overlap,wall=relax(p,L,it,.52,.33);trace.append(dict(target=L,remaining_overlap=overlap,remaining_wall=wall))
  # Test strict target first, then a diagnostic legal bound with the same bearing/faces.
  z={}
  for cap in [7.98,8.-1e-8,8.85]:
   q=center(p,cap);a=refit(q,cap,.80,clearance=1.5e-6);ns=f'{cap:.8f}'
   if a is None:z[ns]={'fit':False};continue
   v=a[1];r=checks(v);z[ns]=dict(fit=True,v20=r,old_lines=line_info(v[:,:2],v[:,2],groups),global_lines=global_info(v[:,:2],v[:,2]),n_ge3=int(np.count_nonzero(np.abs((v[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)>np.deg2rad(3))))
   if not all(t['reason']=='ok' for t in r.values()):raise ValueError(r)
   np.savetxt(name+'_final.csv',v,delimiter=',',fmt='%.16g')
  result[name]=dict(source=ini,trace=trace,refits=z)
  print(name,trace,[(k,float(v['v20']['decimal']['side']) if v['fit'] else None) for k,v in z.items()],flush=True)
 Path('compression.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
