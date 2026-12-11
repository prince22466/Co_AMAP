from pathlib import Path
import numpy as np,sys,json,time,math
from functools import reduce
from operator import or_
name=sys.argv[1];p=np.loadtxt(name+'_q.txt',ndmin=2);n=len(p);D=np.loadtxt('toy_input.txt' if name=='toyloop' else 'donor.txt',ndmin=2);path=np.loadtxt(name+'.txt');active=sorted(set(path[:,2].astype(int)) - {-1});best=[];e=np.loadtxt(name+'_conf.txt',dtype=int,ndmin=2);order=sorted(range(n),key=lambda j:(((path[:,:2]-p[j,:2])**2).sum(1).argmin(),p[j,0],p[j,1],p[j,2]));rev=np.empty(n,dtype=int);rev[order]=np.arange(n);pre=p;p=p[order];all_=(1<<n)-1;adj=[all_^(1<<i) for i in range(n)];
for j,k in rev[e]:j,k=int(j),int(k);adj[j]^=1<<k;adj[k]^=1<<j
# Start with the owned K if represented. Toy is seeded from K+1 integer corners on the constructed cycle.
seed=path[:,:2] if name=='toyloop' else D[active,:2];wanted=np.zeros(len(seed)) if name=='toyloop' else D[active,2];idx=[]
for u,a in zip(seed,wanted):
 ii=((p[:,:2]-u)**2).sum(1)+(p[:,2]-a)**2;j=ii.argmin();
 if ii[j]<1e-19:idx.append(int(j))
if all(adj[j]>>k&1 for ii,j in enumerate(idx) for k in idx[:ii]): best=[] if name=='toyloop' else idx
# Test whether any *additional* full square can be admitted vs this same-count donor. Enumerates all if under cap.
def colors(P):
 order=[];color=[];k=0
 while P:
  k+=1;avail=P
  while avail:
   t=avail&-avail;j=t.bit_length()-1;P^=t;avail^=t;avail&=~adj[j];order.append(j);color.append(k)
 return order,color
started=time.monotonic();timed=False;nodes=0;limit=8
rootub=colors(all_)[1][-1]
def solve(C,P):
 global best,timed,nodes
 nodes+=1
 if nodes%128==0 and time.monotonic()-started>limit:timed=True;return
 order,b=colors(P)
 for k in reversed(range(len(order))):
  if timed or len(C)+b[k]<=len(best):return
  j=order[k];new=P&adj[j]
  if new:solve(C+[j],new)
  elif len(C)+1>len(best):best=C+[j]
  P^=1<<j
solve([],all_)
q=np.r_[np.delete(D,active,axis=0),p[best]];np.savetxt(name+'_strict.csv',q,fmt='%.17g',header='x,y,angle',delimiter=',',comments='');print(json.dumps(dict(loop=name,full_count=len(q),K=len(active),circ_count=len(best),size=n,states=nodes,upper=rootub if timed else len(best),timeout=timed,greedy_color_bound=rootub)))
