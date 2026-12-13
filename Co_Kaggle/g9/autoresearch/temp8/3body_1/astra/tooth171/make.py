"""Exact rational contact recurrences in tilted u,v support coordinates; all gaps are open."""
from fractions import Fraction as F
import itertools,sys,math,json,csv,os
from pathlib import Path
C,S,FH,R=F(4,5),F(3,5),F(7,10),F(6,5)
def interval(a,b,g):
 return tuple(sorted(((a-g)/b,(a+g)/b)))
def uv(x,y):return C*x+S*y,-S*x+C*y
def xy(u,v):return C*u-S*v,S*u+C*v

def banks(m,L,cut,tip,reg):
 A=[]
 for i in range(m):
  for j in range(m):
   x=F(1,2)+i;y=F(1,2)+j
   if i+j<=cut:A += [(x,y),(L-x,L-y)]
   if i+j<=m-4 or (i+j==m-3 and i%5==reg and tip):A +=[(L-x,y),(x,L-y)]
 return sorted(set(A))

def allowed(u,A,L):
 # wall conditions for fixed u
 wide=os.environ.get("SUPPORT_SPAN"); loL,hiL=(map(F,wide.split(":")) if wide else (L,L));lo=max((C*u-(hiL-FH))/S,(FH-S*u)/C);hi=min((C*u-FH)/S,((hiL-FH)-S*u)/C)
 if lo>hi:return []
 obs=[]
 for (x,y) in A:
  ranges=[]
  for LL in ((loL,hiL) if wide else (L,)):
   xx=x+(LL-L if (2*x).denominator!=1 else F(0)); yy=y+(LL-L if (2*y).denominator!=1 else F(0)); U,V=uv(xx,yy)
   if abs(u-U)>=R:break
   ranges.extend([interval(C*u-xx,S,R),interval(yy-S*u,C,R),(V-R,V+R)])
  else:
   l=max(z[0] for z in ranges);r=min(z[1] for z in ranges)
   if r>l and r>lo and l<hi:obs.append((l,r))

 # Don't coalesce touching open intervals: their shared endpoint is feasible.
 free=[(lo,hi)]
 for l,r in sorted(obs):
  nxt=[]
  for a,b in free:
   if b<=l or a>=r:nxt.append((a,b));continue
   if a<=l:nxt.append((a,l))
   if r<=b:nxt.append((r,b))
  free=nxt
 return free

def mkstates(k,phase,sh,A,L):
 cen=F(k)+phase;D={s:allowed(cen+s,A,L) for s in [-sh,F(0),sh]};reg=set([()]);bound=max([0]+[int(max(b for z in D.values() for _,b in z)-min(a for z in D.values() for a,_ in z))+1] if any(D.values()) else [0]);
 for n in range(1,min(11,bound)+1):
  for bot,top in itertools.product([-sh,F(0),sh],repeat=2):
   sig=([bot]+[F(0)]*(n-2)+[top]) if n>1 else [bot]
   # Greedy earliest/latest are exact for ordered variables from interval unions, consecutive spacing >=1.
   low=[];cur=-10**5
   for s in sig:
    g=[max(a,cur) for a,b in D[s] if max(a,cur)<=b]
    if not g:break
    low.append(min(g));cur=low[-1]+1
   if len(low)!=n:continue
   if n==11:raise ValueError('column has eleven teeth; extend the search bound')
   high=[];cur=10**5
   for s in sig[::-1]:
    g=[min(b,cur) for a,b in D[s] if a<=min(b,cur)]
    if not g:break
    high.append(max(g));cur=high[-1]-1
   high=high[::-1]
   for h in range(n+1):
    v=low[:h]+high[h:];reg.add(tuple((cen+s,w) for s,w in zip(sig,v)))
 return sorted(reg,key=lambda a:(-len(a),a))

def clipping(m,L,cut,tip,reg,phase,sh,override=None):
 A=banks(m,L,cut,tip,reg) if override is None else override;layers=[];independent=0
 # scan all u slots that could intersect positive container; retain the empty ones for adjacency semantics.
 for k in range(-1,int((C+S)*L)+2):
  st=mkstates(k,phase,sh,A,L);layers.append(st);independent+=len(st[0]);
 # use exact common-denominator integers for all neighbor conflicts; same tilted bearing => L-infinity test.
 den=math.lcm(*[t.denominator for st in layers for s in st for p in s for t in p]);intlay=[[tuple((int(x*den),int(y*den)) for x,y in state) for state in st] for st in layers];dp=[0];prev=[()];parent=[]
 for g in intlay:
  v=[];pt=[];order=sorted(range(len(prev)),key=dp.__getitem__,reverse=True)
  for t in g:
   for j in order:
    if all(abs(a-c)>=den or abs(b-d)>=den for a,b in t for c,d in prev[j]):break
   v.append(dp[j]+len(t));pt.append(j)
  dp=v;prev=g;parent.append(pt)
 j=max(range(len(dp)),key=dp.__getitem__);tiles=[]
 for ix in reversed(range(len(layers))):tiles+=list(layers[ix][j]);j=parent[ix][j]
 return A,tiles,dict(bound=len(A)+independent,states=sum(map(len,layers)),coupled=len(A)+len(tiles),A=len(A),columns=max(len(st[0]) for st in layers),nonspline=sum((u-phase).denominator!=1 for u,v in tiles))

def emit(name,A,t):
 # contacts can be exact equalities, so dilate only centers by 3e-9 before serialization.
 rows=[(float(x),float(y),0.) for x,y in A]+[(*map(float,xy(u,v)),math.atan2(3,4)) for u,v in t];
 with open(name,'w') as f:
  w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows([[format(x*1.000000003,'.17g'),format(y*1.000000003,'.17g'),format(a,'.17g')] for x,y,a in rows]);
if __name__=='__main__':
 m=int(sys.argv[1]);L=F(m)+F(4,7) if m<13 else F(135699,10000);cases=[(2,1,3,F(3,10)),(2,1,2,F(3,10)),(2,1,0,F(3,10)),(2,0,3,F(3,10)),(1,1,3,F(3,10))] if m>=13 else [(2,1,3,F(3,10))];out=[]
 for ix,(cut,tip,reg,phase) in enumerate(cases):
  for flag,sh in [('rigid',F(0)),('free',F(4,21))]:
   A,t,d=clipping(m,L,cut,tip,reg,phase,sh);r=dict(case=ix,mode=flag,**d);out.append(r);emit(f'm{m}_{ix}_{flag}.csv',A,t);print(r,flush=True)
 Path('m%d.json'%m).write_text(json.dumps(out,indent=2)+'\n')
