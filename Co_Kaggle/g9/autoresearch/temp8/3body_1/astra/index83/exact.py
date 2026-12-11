"""Independent rational geometry checks for each used cover edge; no optimization."""
import json,sys,math
from fractions import Fraction as F
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path
import numpy as np
from experiment import make,graph,cliques,bits,need,ARMS
Q=10**10
@lru_cache(None)
def axis(a):
 a=F(a);need(abs(a)<F(4,5),'angle bound');c=sum((-1)**k*a**(2*k)/math.factorial(2*k)for k in range(9));s=sum((-1)**k*a**(2*k+1)/math.factorial(2*k+1)for k in range(9));need(F(4,5)**18/math.factorial(18)<F(1,10**16),'Taylor tail')
 return round(c*Q),round(s*Q)
def pose(r,guard):
 x,y,a=r;u,v=axis(format(a,'.17g'))
 return round(F(format(x*guard,'.17g'))*Q),round(F(format(y*guard,'.17g'))*Q),u,v
def twice_slack(z,w):
 x,y,c,s=z;X,Y,C,S=w;dx,dy=x-X,y-Y;return Q*Q+abs(c*C+s*S)+abs(s*C-c*S)-2*max(abs(dx*c+dy*s),abs(-dx*s+dy*c),abs(dx*C+dy*S),abs(-dx*S+dy*C))
def main(src):
 q,t,R,info=make(src);result={};f=json.load(open('search.json'))
 for a in ARMS:
  ts=['ax','dia']+(['plus']if a=='plus'else ['minus']if a=='minus'else ['plus','minus']if a=='joint'else[]);idx=np.flatnonzero(np.isin(t,ts));z=q[idx];A=graph(z);C=cliques(len(z),A);r=f[a]['solver'];edges=set();cover=[0]*len(z);weight=0
  for j,w in r['mult']:
   need(type(w)is int and w>0,'weight');c=list(bits(C[j]));weight+=w
   for i in c:cover[i]+=w
   for i,v in enumerate(c):
    for u in c[:i]:edges.add((u,v))
  for i,w in r['singleton_repairs']:cover[i]+=w;weight+=w
  need(min(cover)>=10**7 and weight<83*10**7,'fractional capacity')
  G={}
  for tag,guard in [('nominal',1.),('after_export_guard',1+3e-7)]:
   yy=[pose(p,guard)for p in z];need(all(abs(x)<11*Q and abs(y)<11*Q for x,y,_,_ in yy),'box')
   mn=min(twice_slack(yy[i],yy[j])for i,j in edges);need(mn>400*Q,'strict interior by conservative error');G[tag]=str(F(mn,2*Q*Q))
  excess=weight-82*10**7;forbid=sum(c-10**7>excess and t[idx[i]]in ['plus','minus']for i,c in enumerate(cover))
  result[a]=dict(used_edges=len(edges),positive_cliques=len(r['mult']),total_weight=str(F(weight,10**7)),min_charge=str(F(min(cover),10**7)),min_approx_strict_penetration=G,new_sites_individually_ruled_out_of_any_82_by_this_dual=int(forbid))
 return result
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),sort_keys=True,indent=2))
