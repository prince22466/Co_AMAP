"""Independent continuous-interval count using closed free gaps + exact packing to either extremum."""
from pathlib import Path
from fractions import Fraction as F
import json,sys,math
from bound import PI0,PI1
def atan(z,k):
 s=sum((-1)**i*z**(2*i+1)/(2*i+1)for i in range(k))
 t=s+(-1)**k*z**(2*k+1)/(2*k+1);return min(s,t),max(s,t)
def run(o):
 x,y=atan(F(1,5),33);u,v=atan(F(1,239),10);assert PI0<16*x-4*v<=16*y-4*u<PI1
 W=F('20.84');eps=F('0.978');res=[]
 for c in json.loads((o/'allangle.json').read_text())['cases']:
  legs=[]
  for l in c['legs']:
   blocks=[tuple(map(F,a['interval'])) for a in l['blocking_inner_rects']]
   # Sweep right-to-left, equivalent by reflection. No reuse of producer's interval union.
   candidates=[W-F(1,2)];z=candidates[0];chosen=[]
   while z>=F(1,2):
    while True:
     lowers=[a for a,b in blocks if a<z<b]
     if not lowers:break
     z=min(lowers)
    if z<F(1,2):break
    chosen.append(z);z-=eps
   assert len(chosen)==l['cap'];legs.append(len(chosen))
  res.append(dict(signs=c['signs'],reverse_greedy=legs,shared_cap=sum(legs)-1))
 out=dict(machin_pi_interval_strict=True,counts=res,largest_relaxed_shared_cap=max(v['shared_cap']for v in res));(o/'independent.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
