from mod import *
from transfer_patch import serialize,verify
import hashlib,mpmath as mp,csv,io
from decimal import Decimal as DD
def inverse(x,e,flip):
 if flip:x=(x[1],x[0])
 return (x[0]*e[0]-x[1]*e[1],x[0]*e[1]+x[1]*e[0])
def sup(a,u):return (abs(dot(a,u))+abs(col(u,a)))/2
def lower(A,b,e,flip,ph,count):
 # Put actual lower-bound units inside a slightly eroded feasible-center polygon; use >1 pitch.
 eps=F(1,10**8);v=[rot(a,e) for a in A]
 if flip:v=[(y,x) for x,y in v]
 C=meet(v,[u-(abs(n[0])+abs(n[1]))/2-eps*(abs(n[0])+abs(n[1])) for n,u in zip(v,b)]);pitch=1+eps;items=[]
 for k in range(floor(min(x for x,y in C))-2,ceil(max(x for x,y in C))+2):
  x=ph+k*pitch;z=chord(C,x)
  if z is None:continue
  for i in range(floor((z[1]-z[0])/pitch)+1):items.append((inverse((x,z[0]+pitch*i),e,flip),e))
 assert len(items)==count,(len(items),count);return items
def check(A,b,items):
 world=min(v-dot(a,p)-sup(a,u) for p,u in items for a,v in zip(A,b));pair=min(max(abs(dot(sub(p,q),ax))-sup(ax,u)-sup(ax,w) for ax in [u,(-u[1],u[0]),w,(-w[1],w[0])]) for i,(p,u) in enumerate(items) for q,w in items[:i]);assert world>0 and pair>0,(world,pair);return str(world),str(pair)
def main(o):
 r=json.loads((o/'screen.json').read_text())[0];m=r['m'];n=r['r'];t=F(*r['t']);phase=F(r['phase'],3);A,b,items=primitive(m,n,t,phase);Q=meet(A,b);phys={}
 def witness(label,its):
  wall,sep=check(A,b,its);(o/f'{label}_rational.json').write_text(json.dumps([[str(x),str(y),str(c),str(s)] for (x,y),(c,s) in its]));q=np.array([[float(z[0]),float(z[1]),np.arctan2(float(u[1]),float(u[0]))] for z,u in its]);bs=serialize(q);v=verify(bs,len(q));assert all(c['reason']=='ok' for c in v.values());(o/f'{label}.csv').write_bytes(bs)
  # Recompute halfspace enclosure after CSV serialization in high precision; v20 independently checks inter-tile overlaps.
  mp.mp.dps=70;real=lambda f:mp.mpf(f.numerator)/int(f.denominator);jmin=mp.inf
  for row in csv.DictReader(io.StringIO(bs.decode())):
   x,y,ang=[mp.mpf(row[z]) for z in ['x','y','angle']];c=mp.cos(ang);s=mp.sin(ang)
   for (ax,ay),bb in zip(A,b):
    X,Y=real(ax),real(ay);jmin=min(jmin,real(bb)-X*x-Y*y-(abs(X*c+Y*s)+abs(-X*s+Y*c))/2)
  assert jmin>0;phys[label]=dict(count=len(its),rational_min_wall_slack=wall,rational_min_SAT_pair_slack=sep,CSV_literal_min_high_precision_chamber_slack=str(jmin),sha256=hashlib.sha256(bs).hexdigest(),v20=v)
 witness('mixed',items);bounds=[]
 for e,ac,nm in zip([(F(1),F(0)),basis(t)],r['controls'],['upright','slanted']):
  bestlo=max(ac['arms'],key=lambda x:x[0]);besthi=min(ac['arms'],key=lambda x:x[2]);# The coarse phases select hypotheses only; all decisions below are rational.
  phlo=F(str(round(bestlo[1],5)));phhi=F(str(round(besthi[3],5)));C,E=transformed(A,b,e,besthi[4]);hi,lines=scan(E,True,phhi);lo=bestlo[0];w=lower(A,b,e,bestlo[4],phlo,lo);witness(nm,w);assert hi>=lo
  bounds.append(dict(control=nm,bearing_vector=list(map(str,e)),upper=hi,witness_lower=len(w),tight=hi==len(w),marker_phase=str(phhi),swap_axes=besthi[4],lines=[[str(x),str(a),str(b),int(k)] for x,a,b,k in lines],lower_phase=str(phlo),lower_swap_axes=bestlo[4]))
 res=dict(m=m,r=n,half_angle_parameter=str(t),switch_phase=str(phase),mixed=len(items),inclined=sum(u!= (1,0) for z,u in items),quadrilateral=[[str(x),str(y)] for x,y in Q],halfplanes=[list(map(str,a))+[str(v)] for a,v in zip(A,b)],area=str(abs(sum(col(x,y) for x,y in zip(Q,Q[1:]+Q[:1])))/2),matched_uniform_controls=bounds,actual_pose_checks=phys,finite_two_bearing_advantage=all(g['upper']<len(items) for g in bounds))
 (o/'exact.json').write_text(json.dumps(res,indent=2));print(res['mixed'],res['inclined'],res['area'],[(g['witness_lower'],g['upper']) for g in bounds],phys['mixed']['v20'])
if __name__=='__main__':main(Path(sys.argv[1]))
