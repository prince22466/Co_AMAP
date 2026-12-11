"""Rigorous continuum bands of pinwheel geometry by containing each fan in a larger triangle."""
import argparse,math,json
from fractions import Fraction as F
from pathlib import Path
from .capacity import polygon
from .widen import certificate
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);z=a.parse_args()
 L=F('12.98');ends=[F('-.415')+i*F('.83')/12 for i in range(13)];arcs=list(zip(ends[:-1],ends[1:]))
 # Large bands first; guarded halves only around still-open intervals.
 points=[F('.99')+i*F('.25') for i in range(23)];assert points[-1]==L/2
 out=[dict(lo='0',hi='99/100',core_upper=12,fan_upper=0,whole_upper=144,reason='vertical caliper below one')]
 cache={}
 def check(lo,hi,depth):
  A=L-lo;B=hi
  mc=math.isqrt(int(A*A+lo*lo))
  q=certificate(polygon(A,B)[0],arcs)
  U=mc*mc+4*q['cap']
  if U>=157 and depth>0:
   mid=(lo+hi)/2
   check(lo,mid,depth-1);check(mid,hi,depth-1);return
  out.append(dict(lo=str(lo),hi=str(hi),A_upper=str(A),B_upper=str(B),core_upper=mc,fan_upper=q['cap'],whole_upper=U,certificate=q))
  z.out.write_text(json.dumps(out,indent=2))
 for lo,hi in zip(points[:-1],points[1:]):
  check(lo,hi,1)
 close=sum(F(t['hi'])-F(t['lo']) for t in out if t['whole_upper']<157)
 print('closed',float(close),'of',float(L/2),'in',len(out),'bands; open',[(float(F(t['lo'])),float(F(t['hi'])),t['whole_upper']) for t in out if t['whole_upper']>=157])
if __name__=='__main__':main()
