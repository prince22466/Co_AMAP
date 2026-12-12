"""Independent exact proof reader. Reconstructs all marker-line bounds by a separate
6-halfspace slice of the center LP, never constructing a Minkowski hull or reusing mod.py."""
from fractions import Fraction as F
import itertools,sys,json,hashlib
from pathlib import Path
from math import floor,ceil
from transfer_patch import verify
def linvert(a,b):
 x,y,c=a;u,v,d=b;det=x*v-u*y
 return None if not det else ((v*c-y*d)/det,(x*d-u*c)/det)
def vertices(S):
 return [pt for a,b in itertools.combinations(S,2) if (pt:=linvert(a,b)) is not None and all(x*pt[0]+y*pt[1]<=d for x,y,d in S)]
def main(o):
 z=json.loads((o/'exact.json').read_text());S=[tuple(map(F,a)) for a in z['halfplanes']];witness={}
 for label,ct in [('mixed',49),('upright',47),('slanted',48)]:
  f=o/(label+'_rational.json');rows=[tuple(map(F,t)) for t in json.loads(f.read_text())];assert len(rows)==ct and all(c*c+s*s==1 for x,y,c,s in rows);G=[]
  for x,y,c,s in rows:
   vs=[(x+(a*c-b*s)/2,y+(a*s+b*c)/2) for a,b in itertools.product([-1,1],repeat=2)];assert all(k*u+l*v<d for u,v in vs for k,l,d in S)
   for xx,yy,cc,ss,vv in G:
    def inter(axis):
     k,l=axis;lo=min(k*a+l*b for a,b in vv);hi=max(k*a+l*b for a,b in vv);ll=min(k*a+l*b for a,b in vs);hh=max(k*a+l*b for a,b in vs);return min(hi,hh)-max(lo,ll)
    assert min(inter(axis) for axis in [(c,s),(-s,c),(cc,ss),(-ss,cc)])<0
   G.append((x,y,c,s,vs))
  b=(o/(label+'.csv')).read_bytes();v=verify(b,ct);assert v==z['actual_pose_checks'][label]['v20'] and all(t['reason']=='ok' for t in v.values());witness[label]=dict(count=ct,rational_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),csv_sha256=hashlib.sha256(b).hexdigest(),v20=v)
 proofs=[]
 for w in z['matched_uniform_controls']:
  c,s=map(F,w['bearing_vector']);angle=(c,s);lines=[]
  for a,b,d in S:
   x=a*c+b*s;y=-a*s+b*c
   if w['swap_axes']:x,y=y,x
   lines.append((x,y,d-(abs(x)+abs(y))/2))
  poly=vertices(lines);phase=F(w['marker_phase']);xl=min(x for x,y in poly)-F(1,2);xr=max(x for x,y in poly)+F(1,2)
  parts=[]
  for k in range(ceil(xl-phase),floor(xr-phase)+1):
   x=phase+k;feas=vertices(lines+[(F(1),F(0),x+F(1,2)),(F(-1),F(0),-x+F(1,2))])
   if not feas:continue
   lo=min(y for xx,y in feas)-F(1,2);hi=max(y for xx,y in feas)+F(1,2);parts.append([str(x),str(lo),str(hi),floor(hi-lo)])
  assert parts==w['lines'] and sum(p[-1] for p in parts)==w['upper']==w['witness_lower'];proofs.append(dict(control=w['control'],exact_lines=len(parts),upper=sum(p[-1] for p in parts)))
 assert z['finite_two_bearing_advantage'];result=dict(kind='finite nonperiodic quadrilateral; no general common-angle or square-score claim',witness=witness,upper=proofs);(o/'checks.json').write_text(json.dumps(result,indent=2));print(proofs)
if __name__=='__main__':main(Path(sys.argv[1]))
