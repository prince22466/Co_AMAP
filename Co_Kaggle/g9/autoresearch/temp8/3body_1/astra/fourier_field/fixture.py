"""Independent 25-site mixed-pose decoder/certificate control. Never used to start a search."""
from fractions import Fraction as F
import math,csv,json
from functools import lru_cache
from pathlib import Path
C=F
def rot(t):return ((1-t*t)/(1+t*t),2*t/(1+t*t))
def make():
 dirs=[C(0),C(1,7),C(-1,5),C(1,3),C(1,9),C(-1,4),C(1,6)]
 centers=[('.7','.75'),('2.16','.80'),('3.65','.73'),('5.12','.82'),('1.38','2.1'),('2.91','2.18'),('4.41','2.15')];out=[]
 for i,((x,y),t)in enumerate(zip(centers,dirs)):
  for d,w in [(-1,11),(0,9),(1,13)]:out.append((C(x)+C(7*d,100),C(y)+C(4*d,100),t+C(d,100),w))
 for x,y,t in [('1.45','.86','.02'),('2.91','.8','.22'),('4.4','.8','-.14'),('2.1','2.1','.1')]:out.append((C(x),C(y),C(t),1))
 return out
def clash(p,q):
 x,y,t,_=p;u,v,s,_=q;c,d=rot(t);a,b=rot(s);d0=(1+abs(a*c+b*d)+abs(a*d-b*c))/2+F(3,10**6)
 return max(abs((x-u)*i+(y-v)*j) for i,j in [(c,d),(-d,c),(a,b),(-b,a)])<d0
def run():
 p=make();n=len(p);B=[[int(clash(z,t))for z in p]for t in p]; masks=[sum(b<<i for i,b in enumerate(row))for row in B]
 @lru_cache(None)
 def opt(m):
  if not m:return 0
  i=(m&-m).bit_length()-1;return max(opt(m^(1<<i)),1+opt(m&~masks[i]))
 w=[q[-1]for q in p];tot=sum(w);ms=lambda:[sum(s*t for s,t in zip(row,w))for row in B];mu=ms();f=sum(s*t for s,t in zip(w,mu));steps=0
 while True:
  live=[i for i,s in enumerate(w)if s];pair=next(((i,j)for ii,i in enumerate(live)for j in live[ii+1:]if B[i][j]),None)
  if pair is None:break
  i,j=pair;mu=ms();good,bad=(i,j)if mu[i]<=mu[j]else(j,i);prev=sum(x*y for x,y in zip(w,mu));w[good]+=w[bad];w[bad]=0;after=sum(x*y for x,y in zip(w,ms()));assert after<=prev;steps+=1
 lo=(tot**2+f-1)//f;hi=opt((1<<n)-1);assert lo<=len(live)<=hi
 with open('fixture_decoded.csv','w')as fp:
  wr=csv.writer(fp);wr.writerow(['x','y','angle'])
  for i in live:
   x,y,t,_=p[i];wr.writerow([format(float(x),'.17g'),format(float(y),'.17g'),format(2*math.atan(float(t)),'.17g')])
 return dict(poses=n,known_exact_oracle=hi,integer_conflict_energy=f,mass_squared=tot**2,minimum_proved=lo,decoded=len(live),coalescences=steps,negative_pose_bearings=sum(p[i][2]<0 for i in live),live=live)
if __name__=='__main__':print(json.dumps(run(),indent=2))
