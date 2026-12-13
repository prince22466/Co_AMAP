from pathlib import Path
from itertools import combinations
from functools import cmp_to_key
from collections import Counter
import csv, hashlib, json
S=1600
def signed(a,b):
 if a*b>=0:return (a+b>0)-(a+b<0)
 return 1 if (a>0)==(a*a>2*b*b) else -1
def outside(x,y,a,b):return signed(x-a,y-b)>=0 or signed(-x-a,-y-b)>=0
def add(a,b):return a[0]+b[0],a[1]+b[1]
def sub(a,b):return a[0]-b[0],a[1]-b[1]
def mod(a):
 x,y=a
 k=(x+y)//S
 while signed(x-k*S,y)<0:k-=1
 while signed(x-(k+1)*S,y)>=0:k+=1
 return x-k*S,y
def half(t):
 assert not(t[0]%2 or t[1]%2)
 return t[0]//2,t[1]//2
Q={ (0,0) }; V={ (0,0) }; X={(0,14796),(0,-14796)}; Y=X.copy()
h=792
for arm in (0,1):
 def A(i,j):
  return int(i>=9) if arm else int(i>=14 or (i>=4 and i+j>=17))
 for i in range(18):
  for j in range(18):
   p,r=A(i,j),A(j,i)
   for e in (-1,1):
    Q.add(mod((800, (i+j+1-18+e)*800+(p+r-1)*h//2)))
    V.add(mod((800, (j-i+e)*800+(r-p)*h//2)))
    X.add(mod((0, (2*i+1-18+e)*800+(2*p-1)*h//2)))
    Y.add(mod((0, (2*j+1-18+e)*800+(2*r-1)*h//2)))
X,Y={mod(z) for z in X},{mod(z) for z in Y}
E=set()
def put(u,v):E.add((mod(u),mod(v)))
for u in Q:
 for v in V:put(u,v)
 for x in X:put(u,sub(u,x))
 for y in Y:put(u,sub(y,u))
for v in V:
 for x in X:put(add(x,v),v)
 for y in Y:put(sub(y,v),v)
for x in X:
 for y in Y:
  u,v=half(add(y,x)),half(sub(y,x));put(u,v);put(add(u,(800,0)),add(v,(800,0)))
pins=[(u,v) for u in [(0,0),(800,0)] for v in [(0,0),(800,0)]]
cmp=lambda f,g:signed(*sub(f[0],g[0])) or signed(*sub(f[1],g[1]))
phases=pins+sorted(E-set(pins),key=cmp_to_key(cmp))
ledger=list(csv.DictReader(open('ledger.csv')))
assert len(ledger)==len(phases)==9030
usage={'A':Counter(),'C':Counter()}
for ix,(row,phase) in enumerate(zip(ledger,phases)):
 n=int(row['D'])
 assert int(row['id'])==ix and tuple(int(row[x]) for x in ('ua','ub','wa','wb'))==phase[0]+phase[1]
 for k in ('A','C'):
  kmax=int(row[k+'_mis'])
  assert kmax==324+n-int(row[k+'_match'])==324
  usage[k][int(row[k+'_usedD'])]+=1
line_counts=[len(Q),len(V),len(X),len(Y)]
witness={}
for p in sorted(Path('.').glob('*_[AC].txt')):
 lines=p.read_text().splitlines();s,a,b,*rest=map(int,lines[0].split());R=[];assert s==S and len(lines)==1+rest[-1]
 for ln in lines[1:]:
  t,*f=ln.split();i,j,x,y,z,w=map(int,f);u,v=(800,0) if t=='U' else (0,800)
  for A,B in [(x,y),(z,w)]: assert signed(A-u,B-v)>=0 and signed(a-A-u,b-B-v)>=0
  R.append((t,x,y,z,w))
 for (t,x,y,z,w),(k,X,Y,Z,W) in combinations(R,2):
  x-=X;y-=Y;z-=Z;w-=W
  ax=(1600,0) if t==k else (800,800);dv=(0,1600) if t==k else (1600,800)
  assert (t+k!='DD' and (outside(x,y,*ax) or outside(z,w,*ax))) or (t+k!='UU' and (outside(x+z,y+w,*dv) or outside(x-z,y-w,*dv)))
 witness[p.name]=dict(n=len(R),pairs=len(R)*(len(R)-1)//2,sha=hashlib.sha256(p.read_bytes()).hexdigest())
print(json.dumps(dict(arrangement_phase_count=len(phases),event_line_counts=line_counts,arm_max_D_histograms=usage,all_paired_max=324,witnesses=witness),sort_keys=True,indent=2))
