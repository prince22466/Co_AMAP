"""Generate a fresh exact integer nonslicing/non-single-rotor positive fixture."""
import random,itertools,functools,math,json,time
from pathlib import Path
def merge(a,b):
 x,y,w,h=a;X,Y,W,H=b
 if x==X and w==W and(y+h==Y or Y+H==y):return (x,min(y,Y),w,h+H)
 if y==Y and h==H and(x+w==X or X+W==x):return(min(x,X),y,w+W,h)
def disjoint(r,R):
 x,y,w,h=r;X,Y,W,H=R;return x+w<=X or X+W<=x or y+h<=Y or Y+H<=y
def in_box(r,L):x,y,w,h=r;return 0<=x<x+w<=L and 0<=y<y+h<=L
def guillotine(p,W,H,values=None):
 # Subset DP: maximum selectable total area, allowing discard and quarter turns,
 # arbitrary continuous registration. With integer-sized rectangles, left/right
 # compaction ensures an equivalent integer-width cut (similarly horizontal).
 N=len(p);mask=(1<<N)-1;values=values or [a*b for a,b in p]
 @functools.lru_cache(None)
 def opt(m,w,h):
  if not m or w<=0 or h<=0:return 0
  if m&(m-1)==0:
   a,b=p[m.bit_length()-1];return values[m.bit_length()-1] if (a<=w and b<=h)or(b<=w and a<=h)else 0
  # Skip a leaf via allowing zero return in split processes, or choose one only.
  area=sum(values[i]for i in range(N)if m>>i&1);best=max(values[i] if ((p[i][0]<=w and p[i][1]<=h)or(p[i][1]<=w and p[i][0]<=h))else 0 for i in range(N)if m>>i&1)
  s=(m-1)&m;lim=min(area,w*h*max(math.ceil(v/(a*b))for v,(a,b)in zip(values,p)))
  while s:
   t=m^s
   if s<t:
    for x in range(1,w):
     z=opt(s,x,h)+opt(t,w-x,h)
     if z>best:best=z
     if best==lim:return best
    for y in range(1,h):
     z=opt(s,w,y)+opt(t,w,h-y)
     if z>best:best=z
     if best==lim:return best
   s=(s-1)&m
  return best
 return opt(mask,W,H),opt.cache_info().currsize
def fullslicing(p,L):
 N=len(p);areas=[0]*(1<<N)
 for m in range(1,1<<N):
  z=m&-m;a,b=p[z.bit_length()-1];areas[m]=areas[m-z]+a*b
 @functools.lru_cache(None)
 def f(m,w,h):
  if areas[m]!=w*h:return False
  if m&(m-1)==0:return sorted(p[m.bit_length()-1])==sorted((w,h))
  s=(m-1)&m
  while s:
   t=m^s;A=areas[s]
   if s<t:
    if A%h==0 and f(s,A//h,h)and f(t,w-A//h,h):return True
    if A%w==0 and f(s,w,A//w)and f(t,w,h-A//w):return True
   s=(s-1)&m
  return False
 return f((1<<N)-1,L,L)
def blocks(rs):
 out=[]
 for k in range(2,len(rs)):
  for I in itertools.combinations(range(len(rs)),k):
   v=[rs[i]for i in I];x=min(a for a,b,w,h in v);y=min(b for a,b,w,h in v);X=max(a+w for a,b,w,h in v);Y=max(b+h for a,b,w,h in v)
   if (X-x)*(Y-y)==sum(w*h for a,b,w,h in v):out.append(I)
 return out
def library(L=9,n=9,num=100000):
 for seed in range(num):
  rng=random.Random(seed);rs=[(x,y,1,1)for x in range(L)for y in range(L)]
  while len(rs)>n:
   # Pick one mergeable pair uniform among all; no recursive partition/cut.
   rows={};cols={}
   for i,(x,y,w,h)in enumerate(rs):rows[x,y,w]=i;cols[x,y,h]=i
   pairs=[]
   for i,(x,y,w,h)in enumerate(rs):
    if (x,y+h,w)in rows:pairs.append((i,rows[x,y+h,w]))
    if (x+w,y,h)in cols:pairs.append((i,cols[x+w,y,h]))
   if not pairs:break
   i,j=rng.choice(pairs);w=merge(rs[i],rs[j]);rs=[r for k,r in enumerate(rs)if k not in(i,j)]+[w]
  if len(rs)!=n:continue
  inn=[i for i,(x,y,w,h)in enumerate(rs)if x and y and x+w<L and y+h<L]
  if len(inn)<2 or len(set(tuple(sorted(t[2:]))for t in rs))<5:continue
  if any(all(not(x<b<x+w)for x,y,w,h in rs)for b in range(1,L))or any(all(not(y<b<y+h)for x,y,w,h in rs)for b in range(1,L)):continue
  p=[t[2:]for t in rs]
  if blocks(rs)or fullslicing(p,L):continue
  return dict(L=L,seed=seed,rooms=rs,interior_ids=inn)
def verify(d):
 L=d['L'];rs=d['rooms'];p=[z[2:]for z in rs];assert len(rs)>=6 and all(in_box(r,L)for r in rs)and all(disjoint(a,b)for a,b in itertools.combinations(rs,2))and sum(w*h for x,y,w,h in rs)==L*L
 assert not blocks(rs) and not fullslicing(p,L);n,states=guillotine(p,L,L);assert n<L*L;return dict(d,arbitrary_packing_area=L*L,best_axis_guillotine_area=n,DP_states=states)
if __name__=='__main__':
 import sys
 if '--synth'in sys.argv:
  for L,n in [(7,8),(8,9),(9,9),(8,10)]:
   r=library(L,n,6000)
   if r:Path('fixture.json').write_text(json.dumps(r));break
 print(json.dumps(verify(json.load(open('fixture.json')))),flush=True)
