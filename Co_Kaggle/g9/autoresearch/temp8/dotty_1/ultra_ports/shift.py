"""One analytically selected biased core position per tier, not a packing-parameter sweep."""
import argparse,hashlib,itertools as it,math,json
from pathlib import Path
import numpy as np
from .ports import rotor,pool,solve,certify,PAD,PIN
from .guard import portals,cross_seams,area
from ..insert_configuration import fixed_vertices
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import verify
def shift_core(P,O,L,A):
 lo=PAD-fixed_vertices(P).min((0,1));hi=L-PAD-fixed_vertices(P).max((0,1))
 def evaluate(x):
  Q=P.copy();Q[:,:2]+=x
  R=O.copy();R[:,:2]+=x
  vv=portals(Q,L,A)
  counts=[r['centerline_count_upper'] for r in vv]
  lengths=[sum(z-y for y,z in r['conservative_segments']) for r in vv]
  return dict(shift=x,adjacent_count_pair=max(counts[r]+counts[(r+1)%4] for r in range(4)),total_count=sum(counts),
     length_score=max(lengths[r]+lengths[(r+1)%4] for r in range(4)),Q=Q,R=R)
 zero=evaluate((0,0))
 options=[evaluate(tuple(.92*v for v in x)) for x in it.product(*zip(lo,hi))]
 best=max(options,key=lambda k:(k['adjacent_count_pair'],k['length_score'],k['total_count']))
 return zero,best
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();b=z.baseline;assert hashlib.sha256(b.read_bytes()).hexdigest()==PIN;D=dict(groups(b));data=[]
 for L,m,t,shift in [(4.98,3,28,.12),(6.98,5,28,.18),(12.98,9,36,.12)]:
  angle=math.radians(t);corners={(0,0),(m-1,m-1)}
  P,O=rotor(L,m,angle,shift,corners);assert P is not None
  A=L*math.tan(angle)/(1+math.tan(angle))
  zero,Q=shift_core(P,O,L,A)
  gate=lambda x:{k:(list(v) if k=='shift' else v) for k,v in x.items() if k not in ['Q','R']}
  opts=dict(L=L,m=m,theta=t,centered_gate=gate(zero),biased_gate=gate(Q),arms={})
  if (Q['adjacent_count_pair'],Q['length_score'])<=(zero['adjacent_count_pair'],zero['length_score']):
   data.append(opts|dict(skipped='no larger selected adjacent entrance'));z.out.write_text(json.dumps(data,indent=2));continue
  p=Q['Q'];o=Q['R'];S,lock,A,B=pool(p,o,L,m,angle);opts['core_span']=float(np.ptp(fixed_vertices(p),axis=(0,1)).max());opts['area']=area(L,p,1/24)
  for label,U in [('locked',S[lock]),('open',S)]:
    sel,s=solve(U,L,2,2391);V=certify(p,sel);n=V['n'];V['S13_side']=float(verify((n,D[n]))[2]) if n in D else grid_side(n)
    V['true_crossing_count']=len(cross_seams(V['raw'],len(p),L,angle));opts['arms'][label]=s|V
  data.append(opts);z.out.write_text(json.dumps(data,indent=2))
  print(L,opts['centered_gate'],opts['biased_gate'],[(w,V['n'],V['side'],V['S13_side'])for w,V in opts['arms'].items()],flush=True)
if __name__=='__main__':main()
