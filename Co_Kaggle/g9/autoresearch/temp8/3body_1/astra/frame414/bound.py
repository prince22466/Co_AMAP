"""Exact rational free-leg upper: all wall-tangent bearings, all tangential positions, specified rigid donor mounts."""
from fractions import Fraction as F
import csv,io,sys,itertools,json,math
from pathlib import Path
from transfer_patch import group
W=F(521,25);PI0=F('3.14159265358979323846264338327950288');PI1=PI0+F(1,10**35)
def lo_s(x):return x*(1-x*x/6+x**4/120-x**6/5040)
def hi_s(x):return lo_s(x)+x**9/362880
def lo_c(x):return 1-x*x/2+x**4/24-x**6/720
def hi_c(x):return lo_c(x)+x**8/40320
def support(a):
 k=round(float(2*a/PI0));t0,t1=sorted((a-k*PI0/2,a-k*PI1/2));l=max(t0,-t1,0);u=max(abs(t0),abs(t1));assert u<F('0.79')
 l,u=F(l),F(u);v=lo_c(u)+lo_s(l);w=hi_c(l)+hi_s(u);Q=10**9
 return F(math.floor(v*Q),Q),F(math.ceil(w*Q),Q)
def sqfloor(q):
 K=10**7;return F(math.isqrt(math.floor(q*K*K)),K)
def block(src,xx,yy):
 row=[(x*xx,y*yy,l,h)for x,y,l,h in src];off=[]
 for i in (0,1):off.append([max(r[2]/2-r[i]for r in row),max(r[3]/2-r[i]for r in row)])
 BB=[]
 for x,y,l,h in row:
  b=1/(2*h)
  BB.append([(x+a0,x+a1,b)if i==0 else(y+a0,y+a1,b)for i,(a0,a1) in enumerate(off)])
 return BB
def solve(row,d):
 V=[];obs=[]
 for i,rec in enumerate(row):
  lo,hi,b=rec[d];y0,y1,_=rec[1-d];yt=y0+b
  assert y1+b<W-F('0.708') # center always above the inner donor square.
  if yt<=W-1:continue
  dist=W-F(1,2)-yt;q=F(1,4)-dist*dist;pad=sqfloor(q);assert pad**2<=q
  u=hi-b-pad;v=lo+b+pad
  if u<v:
   V.append([u,v]);obs.append(dict(square=i,interval=list(map(str,[u,v])),rectangle_top=str(yt),x_pad=str(pad)))
 V.sort();S=[]
 for a,b in V:
  if S and a<S[-1][1]:S[-1][1]=max(b,S[-1][1])
  else:S.append([a,b])
 # May count even exactly touching endpoints. Greedy is maximum for intervals restricted by min spacing.
 h=F(1,2);sep=F('0.978');assert (F('0.208'))**2+sep*sep<1;act=[]
 while True:
  for a,b in S:
   if a<h<b:h=b
  if h>W-F(1,2):break
  act.append(h);h+=sep
 return dict(cap=len(act),outer_admissible_centers=list(map(str,act)),spacing=str(sep),blocking_inner_rects=obs,blocked_interval_union=[list(map(str,k))for k in S])
def main(o,src):
 bs=group(src,375);raw=list(csv.DictReader(io.StringIO(bs.decode())));p=[(F(r['x']),F(r['y']),*support(F(r['angle'])))for r in raw];out=[]
 for xx,yy in itertools.product((1,-1),repeat=2):
  b=block(p,xx,yy);s=[solve(b,d)for d in [0,1]];cap=[u['cap']for u in s];out.append(dict(signs=[xx,yy],tangent_leg_caps=cap,shared_corner_upper=sum(cap)-1,separate_two_legs_upper=sum(cap),legs=s));print(xx,yy,cap,'cap',sum(cap)-1)
 assert max(r['shared_corner_upper']for r in out)<39
 (o/'allangle.json').write_text(json.dumps(dict(width=str(W),directions='all wall-tangent tile bearings for four D4 donor corner choices with aligned donor axes',cases=out),indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
