"""One exact three-wire braid and a scalar-only real comparison. No target initialization or search."""
from fractions import Fraction as F
import itertools,json,sys,hashlib
from pathlib import Path
from decimal import Decimal as D, localcontext
from transfer_patch import group,verify
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def det(a,b):return a[0]*b[1]-a[1]*b[0]
def sub(a,b):return (a[0]-b[0],a[1]-b[1])
def edges(p):return list(zip(p,p[1:]+p[:1]))
def sep(p,q):
 n=[]
 for a,b in edges(p)+edges(q):
  c,s=sub(b,a);n.append((-s,c))
 return max(max(min(dot(e,v)for v in p)-max(dot(e,v)for v in q),min(dot(e,v)for v in q)-max(dot(e,v)for v in p))for e in n)
def wire(word):
 v=((F(1),F(0)),(F(3,5),F(4,5)),(F(0),F(1)));u=[0,1,2];polygons=[];true=[]
 for z in word:
  a,b=u[z:z+2];assert a<b;P=(F(0),F(0))
  for j in u[:z]:P=add(P,v[j])
  pol=[P,add(P,v[a]),add(add(P,v[a]),v[b]),add(P,v[b])]
  polygons.append(pol);u[z],u[z+1]=b,a
  if dot(v[a],v[b])==0:true.append(P)
 assert u==[2,1,0] and len(true)==1
 c=sum(sum(det(a,b)for a,b in edges(p))/2 for p in polygons);assert c==F(12,5) and min(sep(a,b)for a,b in itertools.combinations(polygons,2))>=0
 ext=[(min(v[i]for p in polygons for v in p),max(v[i]for p in polygons for v in p))for i in [0,1]]
 return dict(word=word,endpoint=list(map(str,true[0])),selected_square_side='1',host_extents=[[str(a),str(b)]for a,b in ext],covered_area=str(c),all_pairwise_interiors_disjoint=True)
def main(o,baseline):
 b0=wire([0,1,0]);b1=wire([1,0,1]);assert b0['endpoint']==['3/5','4/5'] and b1['endpoint']==['0','0']
 B=group(baseline,124);ar=verify(B,124);s=F(ar['decimal']['side']);d=s-11
 assert ar['decimal']['reason']=='ok' and 0<d<1 and 2*d*d<1
 with localcontext() as ctx:
  ctx.prec=34;lo=D(11)+1/D(2).sqrt();g=lo-D(ar['decimal']['side'])
 stuff=dict(real_count=124,S13_scalar_routes=ar,s13_file_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),rational_incumbent_delta=str(d),exact_one_minus_2delta_squared=str(1-2*d*d),full_core_family_side_at_least='11 + 1/sqrt(2)',family_lower_decimal=str(lo),threshold_margin_decimal=str(g),square_pairs='U/W=121; A/B=3; four other pairings make nonright rhombi for 0<theta<=45deg',numerical_target_search=False,target_coordinates_exposed_to_search=False,physical_local_flip=[b0,b1])
 (o/'checks.json').write_text(json.dumps(stuff,indent=2));print('raw',ar['decimal']['side'],'family lower',lo,'gap',g)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
