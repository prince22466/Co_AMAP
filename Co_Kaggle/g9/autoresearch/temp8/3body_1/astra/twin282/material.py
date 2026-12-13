"""Four-row material only. Exact rational polygons, coordinates multiplied by sqrt(17)."""
from fractions import Fraction as F
import itertools,math,sys,json,csv,io
from pathlib import Path
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
C=F(4);S=F(1);P=F(17,4);DEL=F(15,32)
def need(k,m):
 if not k:raise ValueError(m)
def add(a,b):return (a[0]+b[0],a[1]+b[1])
def sub(a,b):return (a[0]-b[0],a[1]-b[1])
def sc(v,k):return (v[0]*k,v[1]*k)
def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def tile(p,e):
 g=(-e[1],e[0]);return [add(p,sc(add(sc(e,i),sc(g,j)),F(1,2)))for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
def tr(q,k):return [add(p,k)for p in q]
def axes(q):return [sub(q[1],q[0]),sub(q[2],q[1])]
def gap(q,r):
 return max(max(min(dot(p,u)for p in q)-max(dot(p,u)for p in r),min(dot(p,u)for p in r)-max(dot(p,u)for p in q))for u in axes(q)+axes(r))
def forbidden(q,r,dr):
 lo=None;hi=None
 for u in axes(q)+axes(r):
  a,b=min(dot(p,u)for p in q),max(dot(p,u)for p in q);c,d=min(dot(p,u)for p in r),max(dot(p,u)for p in r);v=dot(dr,u)
  if v==0:
   if d<=a or b<=c:return None
  else:
   b0,b1=sorted(((a-d)/v,(b-c)/v));lo=b0 if lo is None else max(lo,b0);hi=b1 if hi is None else min(hi,b1)
   if lo>=hi:return None
 return (lo,hi)
def first_free(A,B,dr):
 iv=[x for q in A for r in B if (x:=forbidden(q,r,dr))is not None];p=F(0)
 while any(l<p<h for l,h in iv):p=max(h for l,h in iv if l<p<h)
 return p
def bbox(Q):
 ext=[(min(p[i]for q in Q for p in q),max(p[i]for q in Q for p in q))for i in (0,1)]
 return [(b-a)for a,b in ext]
def info(Q):
 gg=min(gap(q,r)for q,r in itertools.combinations(Q,2));need(gg>=0,'literal overlap')
 for q in Q:
  e,k=axes(q);need(dot(e,e)==dot(k,k)==17 and dot(e,k)==0,'whole unit')
 bb=bbox(Q);return dict(count=len(Q),exact_min_unnormalized_SAT=str(gg),scaled_bbox=list(map(str,bb)),width=float(bb[0])/math.sqrt(17),height=float(bb[1])/math.sqrt(17))
def row(slip,half):
 A=[];B=[]
 for j in range(4):
  J=F(2*j-3,2)
  for i in range(17):
   sig=1 if i<8 else -1;x=4*i+(0 if slip else -sig*J);y=(P if slip else 4)*J+(i if i<8 else 7-(i-8)+(P/2 if half else 0))
   (A if i<8 else B).append(tile((x,y),(4,sig)))
 d=first_free(A,B,(F(1),F(0)));Q=A+[tr(r,(d,0))for r in B];return Q,info(Q)|dict(scaled_turn_extra=str(d))
def junction(slip):
 # Actual twin seam contributes (15/32)/8 horizontal scaled pitch for intended eight-column bands. No-slip matched uses same macroscopic transform and corner numbers.
 a=4+DEL/8;b=P;co=2*a*b/(a*a+b*b);si=(b*b-a*a)/(a*a+b*b);normal=(-b,a);need(co*co+si*si==1,'rotation')
 def H(i,j):
  sig=1 if i<0 else -1;J=F(2*j+1,2);I=F(2*i+1,2);delta=DEL
  x=4*I+(0 if slip else -sig*J)-sig*delta/2;y=(P if slip else 4)*J+(I+1 if i<0 else F(1,2)-i+P/2)-P/4
  return tile((x,y),(4,sig))
 def V(i,j):
  Q=H(j,i);return [(co*y-si*x,si*y+co*x)for x,y in Q]
 cells=list(itertools.product(range(-2,2),repeat=2));rows=[];winner=None
 for bits in itertools.product((0,1),repeat=4):
  A=[];B=[]
  for i,j in cells:
   isH=i>j or(i==j and bits[i+2]==0)
   if isH:A.append(H(i,j))
   else:B.append(V(i,j))
  if any(gap(q,r)<0 for bank in (A,B)for q,r in itertools.combinations(bank,2)):rows.append([bits,'internal overlap']);continue
  lam=first_free(A,B,normal);Q=A+[tr(q,sc(normal,lam))for q in B];rows.append([bits,str(lam)])
  if winner is None or lam<winner[0]:winner=(lam,bits,Q)
 if not winner:return None,dict(ownership_lambdas=rows,certificate='all internally overlap')
 lam,word,Q=winner;d=float(lam)*math.hypot(float(a),float(b))/math.sqrt(17);charge=4*lam*(a*a+b*b)/17
 return Q,info(Q)|dict(ownership_lambdas=rows,word=word,lambda_min=str(lam),normal_gap=d,uniform_offset_area_over_nominal_four_diagonal_steps=str(charge),world_angle_degrees=math.degrees(math.atan2(float(si),float(co))),rotation_cos=str(co),rotation_sin=str(si))
def save(f,Q):
 rows=[]
 for q in Q:
  p=sc(add(q[0],q[2]),F(1,2));e=axes(q)[0];rows.append([float(p[0])/math.sqrt(17)*(1+4e-7),float(p[1])/math.sqrt(17)*(1+4e-7),math.atan2(float(e[1]),float(e[0]))])
 np.savetxt(f,np.array(rows),fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
def check_file(f,Q):
 rows=list(csv.DictReader(open(f)));need(len(rows)==len(Q),'rows')
 for q,r in zip(Q,rows):
  p=sc(add(q[0],q[2]),F(1,2));e=axes(q)[0];need(abs(float(r['x'])-float(p[0])/math.sqrt(17)*(1+4e-7))<1e-12 and abs(float(r['y'])-float(p[1])/math.sqrt(17)*(1+4e-7))<1e-12 and abs(float(r['angle'])-math.atan2(float(e[1]),float(e[0])))<1e-12,'physical identity')
 out={}
 for n,m in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rr=rows if n=='raw'else pd.read_csv(f,float_precision=m).astype(str).to_dict('records');_,_,v,reason=metric(len(rr),[dict(t,square_id=str(i))for i,t in enumerate(rr)]);need(reason=='ok',f'{f}: {reason}');out[n]=v
 return out
def main(gen):
 out={};config=[('slip_half',lambda:row(True,True)),('slip_zero',lambda:row(True,False)),('nonslip_half',lambda:row(False,True)),('junction_slip',lambda:junction(True)),('junction_nonslip',lambda:junction(False))]
 for name,fun in config:
  Q,z=fun();out[name]=z
  if Q is None:continue
  f=Path(name+'.csv')
  if gen:save(f,Q)
  z['export_three_routes']=check_file(f,Q)
 return out
if __name__=='__main__':print(json.dumps(main('--generate'in sys.argv),indent=2,sort_keys=True))
