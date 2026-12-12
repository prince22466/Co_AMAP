"""Direct own-count n17 benchmark, preselected from the crossing wins, not an easier n=20 box."""
import argparse,hashlib,math,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import verify
from .ports import rotor,pool,solve,certify,PIN
from .guard import portals,cross_seams
from .shift import shift_core
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();b=z.baseline
 assert hashlib.sha256(b.read_bytes()).hexdigest()==PIN;D=dict(groups(b));reference=float(verify((17,D[17]))[2]);L=reference-1e-6;out=[]
 for cfg in [(42,0.,{(0,0),(0,2),(2,0),(2,2)},False),(28,.12,{(0,0),(2,2)},True),(30,.15,set(),False)]:
  angle=math.radians(cfg[0]);P,O=rotor(L,3,angle,cfg[1],cfg[2]);assert P is not None
  A=L*math.tan(angle)/(1.+math.tan(angle));shift=(0.,0.)
  if cfg[3]:
   p,q=shift_core(P,O,L,A);shift=q['shift'];P,O=q['Q'],q['R']
  S,v,A,B=pool(P,O,L,3,angle)
  res=dict(target_n=17,reference=reference,L=L,angle_deg=cfg[0],shift=shift,arms={})
  for mode,U in [('locked',S[v]),('open',S)]:
   sel,r=solve(U,L,3,397);p=certify(P,sel);n=p['n'];p['S13_side']=float(verify((n,D[n]))[2]) if n in D else grid_side(n)
   res['arms'][mode]=r|p|dict(crossings=len(cross_seams(p['raw'],len(P),L,angle)))
  out.append(res);z.out.write_text(json.dumps(out,indent=2));print(cfg[0],[(mode,v['n'],v['side'],v['S13_side'],v['mip_bound'])for mode,v in res['arms'].items()],flush=True)
if __name__=='__main__':main()
