"""Consume complete subdivision independently: convex polygons, exact point-segment distances and edge projections."""
from fractions import Fraction as F
from pathlib import Path
import itertools,sys,json,collections
h=F(1,2);L=F(337,50);R=F(7071,10000)
def add(a,b):return (a[0]+b[0],a[1]+b[1])
def sub(a,b):return (a[0]-b[0],a[1]-b[1])
def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def edges(p):return list(zip(p,p[1:]+p[:1]))
def pin(p,v):return min(cross(sub(b,a),sub(v,a))for a,b in edges(p))
def ds(p,v):
 if pin(p,v)>=0:return F(0)
 d=[]
 for a,b in edges(p):
  e=sub(b,a);u=sub(v,a);t=max(F(0),min(F(1),dot(e,u)/dot(e,e)));s=(u[0]-e[0]*t,u[1]-e[1]*t);d.append(dot(s,s))
 return min(d)
def intersection(P,Q):
 m=[]
 for a,b in edges(P)+edges(Q):
  e=sub(b,a);n=(-e[1],e[0]);p=[dot(n,x)for x in P];q=[dot(n,x)for x in Q];m.append(min(max(p)-min(q),max(q)-min(p)))
 return min(m)
def corners(x,y,u,v):return [(x+i*u[0]+j*v[0],y+i*u[1]+j*v[1]) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
def main(o):
 q=[];f=[2,2,2,4,4,4]
 for i,j in itertools.product(range(6),repeat=2):
  if i in (2,3)and j in (2,3):continue
  x=i+h+F(37,50)*(i>=f[j]);y=j+h+F(37,50)*(j>=f[i]);q.append(corners(x,y,(h,0),(0,h)))
 for k in (2,4):
  m=k+F(37,100);q.append([(m+R,m),(m,m+R),(m-R,m),(m,m-R)])
 markers=[(F(293,100),F(381,100)),(L/2,L/2),(F(381,100),F(293,100))];hist=collections.Counter();mins={}
 def check(B,t):
  if not isinstance(t,str):
   k,l,r=t;X=list(B);Y=list(B);X[2*k+1]=Y[2*k]=(B[2*k]+B[2*k+1])/2;check(X,l);check(Y,r);return
  assert t!='U';op=t[0];j=int(t[1:]);a,b,c,d,e,f=B;box=list(itertools.product([a,b],[c,d]))
  if op=='D':margin=F(1,4)-max(ds(q[j],z)for z in box)
  else:
   x=(a+b)/2;y=(c+d)/2;m=(e+f)/2;co=(1-m*m)/(1+m*m);si=2*m/(1+m*m);r=(1-(b-a)-(d-c))/(2*(1+f-e));assert r>0
   P=corners(x,y,(r*co,r*si),(-r*si,r*co));margin=pin(P,markers[j]) if op=='P' else intersection(P,q[j])
  assert margin>0,(t,margin);mins[op]=min(margin,mins.get(op,margin));hist[op]+=1
 check((h,L-h,h,L-h,-F(5,12),F(5,12)),json.loads((o/'tree.json').read_text()));assert sum(hist.values())==3282
 (o/'independent.json').write_text(json.dumps(dict(verified_leaf_counts=dict(hist),strict_margin_min_per_predicate={k:str(v)for k,v in mins.items()},nonaxis_fixed_polygon_diamond_inscribed_radius=str(R),zero_unresolved=True),indent=2));print('independent verified',dict(hist))
if __name__=='__main__':main(Path(sys.argv[1]))
