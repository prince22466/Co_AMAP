"""Recompute the separator witness with Python big integers; solver not used."""
import json,sys,hashlib
from pathlib import Path
from math import isqrt
from fractions import Fraction as F
def replay(path,out):
 c=json.loads(path.read_text());D=c['rounded_normals_scale'];rows=c['rows'];ks=set()
 for w,i,j,x,y,f in rows:
  assert w>0
  ks.add(i)
  if j>=0:ks.add(j)
 lower_support=F(0);wR=sum(w*D for w,i,j,x,y,sg in rows if j<0 and sg==1)
 Pairs=[];walls=[];graph={i:set() for i in ks}
 for w,i,j,x,y,sg in rows:
  if j>=0:graph[i].add(j);graph[j].add(i);Pairs.append([i,j,x,y])
  else:walls.append([i,'x' if x else 'y',sg])
 for tile in sorted(ks):
  constraints=[];axis=[0,0]
  for w,i,j,ux,uy,sg in rows:
   if tile not in (i,j):continue
   constraints.append((w,ux,uy))
   if j>=0:
    sign=1 if tile==j else -1;axis[0]+=sign*w*ux;axis[1]+=sign*w*uy
   else:axis[0]+=sg*w*ux;axis[1]+=sg*w*uy
  wR+=max(0,-axis[0])+max(0,-axis[1])
  estimates=[]
  for _,vx,vy in constraints:
   projs=[w*(abs(vx*ux+vy*uy)+abs(vx*uy-vy*ux)) for w,ux,uy in constraints]
   rad2=(vx*vx+vy*vy)*10**32;den=isqrt(rad2)+1
   assert den*den>rad2
   estimates.append(F(sum(projs)*10**16,2*den))
  lower_support+=min(estimates)
 bounds=lower_support/wR;assert bounds==F(c['exact_lower_fraction'])
 seen={min(ks)}
 while True:
  z=seen|set().union(*(graph[i] for i in seen))
  if len(z)==len(seen):break
  seen=z
 result=dict(lower_fraction=str(bounds),exceeds_strict_target=bounds>F('18.739305512003614'),rigorous_lower_exceeds='18.73945551187014',verified_decimal_truncation=bounds>F('18.73945551187014'),tiles=len(ks),pairs=len(Pairs),walls=walls,one_connected_tree=len(seen)==len(ks) and len(Pairs)==len(ks)-1,pair_constraints_id_i_j_normal_x_normal_y=Pairs)
 assert result['exceeds_strict_target'] and result['verified_decimal_truncation'];out.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k not in ['lower_fraction','pair_constraints_id_i_j_normal_x_normal_y']})
if __name__=='__main__':replay(*map(Path,sys.argv[1:3]))
