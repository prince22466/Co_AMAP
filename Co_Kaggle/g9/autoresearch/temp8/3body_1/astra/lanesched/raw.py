"""Preregistered ablation: same raw seed, shortlist cardinality and cheap screen count;
mutate transverse coordinate allocation without any tracking/resource constraints."""
from scheduler import *
def gen(n,L,seed,swaps,starts):
 q=start(n,L,seed);rng=np.random.default_rng(seed+69000);cand=[(sat(q)[0],q)];cur=q.copy();e0=sat(q)[0]
 for k in range(swaps):
  if k%48==0:cur=q.copy();e0=sat(cur)[0]
  z=cur.copy();axis=int(rng.integers(2));i,j=rng.choice(n,2,replace=False);z[[i,j],axis]=z[[j,i],axis]
  z[[i,j],axis]+=rng.uniform(-.08,.08,2);h,_=geom(z);z[:,:2]=np.clip(z[:,:2],h[:,None],L-h[:,None]);e=sat(z)[0];cand.append((e,z))
  if e<e0 or rng.random()<.06:cur=z;e0=e
 top=[]
 for _,p in sorted(cand,key=lambda z:z[0]):
  if any(np.linalg.norm(p[:,:2]-z[:,:2])<.05 for z in top):continue
  top.append(p)
  if len(top)>=starts:break
 out=[]
 for p in top:
  s=finish(relax(p,L),None,L+1.6)
  if s is not None:out.append(s)
 return out
if __name__=='__main__':
 for n,L in [(11,3.98),(18,4.98)]:
  log=[];best=1e10
  for r in json.load(open(f'r{n}.json')):
   s=gen(n,L,r['seed'],r.get('tried',0),r.get('starts',0)) if r.get('starts')else[]
   for end,p in s:
    if end<best:best=end;np.savetxt(f'n{n}_raw.csv',p,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
   log.append(dict(seed=r['seed'],sides=[s1 for s1,_ in s]))
  Path(f'raw{n}.json').write_text(json.dumps(log));print(n,best,flush=True)
