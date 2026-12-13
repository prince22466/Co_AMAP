"""One bounded global integral dual: label vertices by a host clique using list recoloring."""
import sys,time,json,random
from probe import P,adj,mem,src,N,B,FULL,bits,d
from graph import need,greedy_color_upper
def nom(n):return min(mem[n])
Doms=[list(bits(z))for z in B]
notadj=[~m&((1<<N)-1)for m in adj]
# Wall-conflict can put a pose in a far-away host's clique; seed rank by true center distance, not just label.
ND=[[]for _ in range(104)]+[sorted(Doms[i],key=lambda h:sum((P[i,:2]-P[h,:2])**2))for i in range(104,N)]
def dual(bins,label):
 # All-overlap labels certify covered vertices are mutually exclusive. Remaining conflict vertices split further.
 groups=[];uncovered=0
 for h,fs in enumerate(bins):
  fs^=1<<h;em=fs
  # order by #incompatibles to isolate as few as possible
  while em:
   u=max(bits(em),key=lambda j:(notadj[j]&em).bit_count());bad=notadj[u]&fs&~(1<<u)
   if bad:fs^=1<<u;uncovered|=1<<u
   em^=1<<u
  groups.append(fs|1<<h)
 groups.extend(q for q,_ in greedy_color_upper(uncovered,adj))
 return groups
def run():
 rr=random.Random(463927);best=None;starts=0;steps=0;T=time.monotonic();records=[]
 while time.monotonic()-T<25 and starts<24:
  starts+=1;bins=[1<<z for z in range(104)];label=list(range(104))+[-1]*(N-104)
  seq=sorted(range(104,N),key=lambda i:(len(Doms[i]),rr.random()))
  for j in seq:
   vals=[((notadj[j]&bins[h]).bit_count(),rr.random()*.05 if starts%3 else rr.random(),h)for h in ND[j]];_,_,h=min(vals);bins[h]|=1<<j;label[j]=h
  bad=set();rank=0
  for i in seq:
   if notadj[i]&bins[label[i]]&~(1<<i):bad.add(i)
  bestloss=len(bad);save=(list(bins),list(label));no=0
  for it in range(8000):
   if not bad or time.monotonic()-T>=25:break
   j=rr.choice(tuple(bad));h0=label[j];bins[h0]^=1<<j;costs=[((notadj[j]&bins[h]).bit_count(),rr.random(),h)for h in ND[j]]
   h=min(costs)[2] if rr.random()>.06 else rr.choice(ND[j]);bins[h]|=1<<j;label[j]=h
   for i in bits((notadj[j]&(bins[h]|bins[h0]))|(1<<j)):
    if i<104:continue
    if notadj[i]&bins[label[i]]&~(1<<i):bad.add(i)
    else:bad.discard(i)
   if len(bad)<bestloss:bestloss=len(bad);save=(list(bins),list(label));no=0
   else:no+=1
   if no>550:break
  steps+=it+1;groups=dual(*save);records.append([starts,bestloss,len(groups)])
  if best is None or len(groups)<len(best):best=groups;print('upper',len(best),records[-1],flush=True)
  if len(best)==104:break
 need(len(set(i for t in best for i in bits(t)))==N and sum(m.bit_count()for m in best)==N,'partition')
 for t in best:
  for i in bits(t):need((t&~(adj[i]|1<<i))==0,'clique')
 open('cover.json','w').write(json.dumps(dict(trials=records,steps=steps,cliques=[list(bits(m))for m in best],upper=len(best)),separators=(',',':')))
if __name__=='__main__':run()
