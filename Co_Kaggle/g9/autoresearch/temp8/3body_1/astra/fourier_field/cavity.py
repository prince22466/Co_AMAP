from field import *
from scipy.ndimage import maximum_filter
import sys,time,json,csv
def nuclei(o,v,ntry,rng):
 # Identify emergent spatial peaks, then score inactive would-be nuclei by how
 # much mass of distinct peaks survives their geometric exclusion. Deliberately
 # do NOT score from an incumbent coordinate file or introduce a central pose.
 total=v.sum(0);mx=maximum_filter(total,size=2*max(1,int(.32/o.h))+1,mode='constant');x,y=np.where((total==mx)&(total>total.max()*.08))
 pts=np.c_[o.x[x],o.x[y]];valid=np.flatnonzero(o.allowed.ravel());q=o.phys.reshape(-1,3)[valid];w=v.ravel()[valid]
 lab=cKDTree(pts).query(q[:,:2]);margin=np.full(len(q),1.);score=np.zeros(len(q));surv=np.zeros(len(q))
 for k in range(len(pts)):
  ii=np.where((lab[1]==k)&(lab[0]<.64))[0]
  if not len(ii):continue
  pp=w[ii].astype(float)**.23+1e-14;pp/=pp.sum();ids=rng.choice(ii,min(44,len(ii)),replace=False,p=pp)
  ok=np.ones(len(q))*len(ids)
  for j in ids:ok-=conflicts(q[j],q)
  f=ok/len(ids);margin=np.minimum(margin,f);score+=np.log(f+.015);surv+=f>.005
 # Some competition for diversity both in position and angle (symmetries modulo 90).
 score+=.7*margin+.018*rng.normal(size=len(q));score+=np.where(lab[0]>.53,.15,0)
 chosen=[]
 for p0 in np.argsort(score)[::-1]:
  if all(np.hypot(*(q[z,:2]-q[p0,:2]))>.60 or abs(np.sin(2*(q[z,2]-q[p0,2])))>.47 for z in chosen):chosen.append(p0)
  if len(chosen)==ntry:break
 return [(valid[k],float(score[k]),int(surv[k]))for k in chosen]
def cond(o,base,tag,steps,rng,seed=0):
 save=o.allowed.copy();mask=o.allowed.ravel().copy();allq=o.phys.reshape(-1,3);support=[]
 for i in base:
  support.append(allq[i]);mask&=~conflicts(allq[i],allq)
 o.allowed=mask.reshape(save.shape)
 try:
  _,v,f=o.solve(rng,it=steps);w,d=decode(o,v,seed,cap=850,nt=2);piv=nuclei(o,v,8,rng);w=np.vstack((np.array(support).reshape(-1,3),w));d.update(full_inverse=1/f[-1],with_pivots=len(w));assert gram(w).sum()==len(w);return w,d,piv
 finally:o.allowed=save
def fit(N,L,ns=2):
 o=Field(L,nxy=12,ang=8);records=[];best={};cases=[]
 for seed in range(ns):
  rr=np.random.default_rng(seed+113);w,d,ss=cond(o,[],'no',110,rr,seed);trials=[([],w,d,ss)]
  for depth in (1,2):
   prev=sorted(trials,key=lambda t:(len(t[1]),t[2]['full_inverse']),reverse=True)[:2]
   cur=[]
   for base,q,dd,piv in prev:
    for m,(v0,sc,sp) in enumerate(piv):
     nb=base+[int(v0)];r=np.random.default_rng(seed*997+m+depth*329);sol,met,nuc=cond(o,nb,'yes',85,r,m+seed);cur.append((nb,sol,met,nuc))
   cases+=trials;trials=cur
   if max(len(v[1])for v in cur)>=N:break
  cases+=trials
  for pivot,sol,m,piv in cases:
   tag='cold'if not pivot else 'cavity';k=len(sol)
   if k>best.get(tag,0):best[tag]=k;np.savetxt(f'solution_{N}_{tag}.csv',sol,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
  print('partial',N,seed,best,flush=True)
 for pivot,sol,m,piv in cases:records.append(dict(pivots=pivot,n=len(sol),metrics=m))
 open(f'cavity_{N}.json','w').write(json.dumps(records,indent=2));return best
if __name__=='__main__':
 for n,L in [(11,3.98),(17,4.95)]:print(n,fit(n,L),flush=True)
