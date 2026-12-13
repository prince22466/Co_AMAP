import os,json,gzip,time,sys,math,itertools
from graph import *
from collections import Counter,defaultdict
d=json.load(gzip.open('pool.json.gz'));P,adj,mem,src=build(d);N=len(P);FULL=(1<<104)-1;B=[a&FULL for a in adj]
need(all(b==0 for b in B[:104]),'host accepted in conflict relaxation');cc=Counter(b.bit_count()for b in B[104:]);print('N',N,'foreign',len(mem)-104,'host blockers',sorted(cc.items()),flush=True)
# Global closure ignores all mutual newcomer conflicts; conceptual source and sink arcs implemented as a min-cut.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow
xs=[];ys=[];zs=[];ss=N;tt=N+1
for j in range(104,N):
 xs.append(ss);ys.append(j);zs.append(1)
 for e in bits(B[j]):xs.append(j);ys.append(e);zs.append(N+1)
for i in range(104):xs.append(i);ys.append(tt);zs.append(1)
C=coo_matrix((np.array(zs,dtype=np.int64),(xs,ys)),shape=(N+2,N+2)).tocsr();gain=N-104-int(maximum_flow(C,ss,tt).flow_value)
print('ignoring newcomer conflicts upper addition',gain,flush=True)
# Every inclusion-minimal positive-gain exchange decomposes over the connected components of its host-blocker incidence.
# A component with >0 gain must exist, even if other components conflict geometrically (dropping them can only help).
hostT=[set()for _ in range(104)];by=defaultdict(int)
for j in range(104,N):
 b=B[j];by[b]|=1<<j
 for i in bits(b):hostT[i].add(b)
def eligible(b):
 ret=by[0];sb=b
 while sb:
  ret|=by.get(sb,0);sb=(sb-1)&b
 return ret
def mis_witness(m,k):
 if k==0:return []
 if m.bit_count()<k:return None
 cl=greedy_color_upper(m,adj)
 if len(cl)<k:return None
 # Exact branching on one clique: choose none or any one of its members.
 g,_=min(cl,key=lambda c:c[0].bit_count());rest=m^g
 for v in bits(g):
  z=mis_witness(rest&~adj[v],k-1)
  if z is not None:return [v]+z
 return mis_witness(rest,k)
def test(kmax):
 seen={0};hits=[];ct={};candct={};store=[];pool={b for b in set(B[104:])if b.bit_count()<=kmax};local=[{b for b in l if b in pool}for l in hostT]
 for b in pool:seen.add(b)
 for k in range(kmax+1):
  level=sorted(b for b in seen if b.bit_count()==k);ct[k]=len(level);probes=0
  for b in level:
   m=eligible(b);probes+=m.bit_count()>=k+1;z=mis_witness(m,k+1)
   if z is not None:
    store.append([list(bits(b)),z]);print('finite positive',k,len(level),list(bits(b)),z,flush=True)
    if len(store)>=15:break
   S=set().union(*(local[i]for i in bits(b)))if b else set()
   for b2 in S:
    w=b|b2
    if w!=b and w.bit_count()<=kmax:seen.add(w)
  candct[k]=probes;print('k',k,len(level),probes,'potential',len(store),flush=True)
  if store:break
 return dict(checked_by_size=ct,screened_over_cardinality=candct,lax_witnesses=store)
if __name__=='__main__':
 ans=test(int(sys.argv[1]));ans.update(pool_size=N,host_blocker_histogram=sorted(cc.items()),closure_gain_upper=gain,cap_guard='.0001');open('probe.json','w').write(json.dumps(ans,indent=2))
