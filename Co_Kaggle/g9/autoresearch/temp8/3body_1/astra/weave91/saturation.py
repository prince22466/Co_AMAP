import os
os.environ.setdefault("REACH_CELL","20000")  # refined four-profile certificate; global reachable.py defaults to 40000
from reachable import *
def propagate(ds):
 trace=[]
 for _ in range(120):
  counts=list(map(len,ds));trace.append(counts)
  if min(counts)==0:return False,trace
  small=np.array([v[:,:2].min(0) for v in ds]);big=np.array([v[:,2:].max(0) for v in ds]);new=[]
  for i,v in enumerate(ds):
   ii=np.arange(len(ds))!=i
   allmax=np.maximum(v[:,None,2:]-small[None,ii,:],big[None,ii,:]-v[:,None,:2]).max(2)
   new.append(v[(allmax>=S).all(1)])
  if list(map(len,new))==counts:return True,trace
  ds=new
 raise RuntimeError('iteration budget')
def screen(b):
 free=full
 for row in b:free&=~exc(key(row))
 mask=np.unpackbits(np.frombuffer(free.to_bytes((N+7)//8,'little'),dtype=np.uint8),bitorder='little')[:N].astype(bool)
 xy=np.stack([xx[mask],yy[mask]],1);site=np.array(list(itertools.product(mesh_int,repeat=2)));ds=[];reachable=[]
 for i,s in enumerate(site):
  cand=xy[(abs(xy-s)<=S//2+R).all(1)]; 
  if len(cand):ds.append(np.c_[np.maximum(cand-R,s-S//2),np.minimum(cand+R,s+S//2)]);reachable.append(i)
 def alloc(skip):
  inc=[i for i in range(len(ds)) if i not in skip];allow=[]
  # Each of k distinct squares can be assigned a DIFFERENT reachable lattice point it
  # strictly contains. A point selected as another center's private witness must not
  # be strictly inside this tile for every center in the current cell.
  for i in inc:
   v=ds[i];other=site[[reachable[j] for j in inc if j!=i]]
   forced=np.maximum(abs(v[:,None,:2]-other),abs(v[:,None,2:]-other)).max(2)<S//2
   allow.append(v[~forced.any(1)])
  return propagate(allow)
 ans,tr=alloc([]);ret=dict(first_pass_counts=[len(v) for v in ds],full_possible=ans,round_min=[min(r) for r in tr]);cap=len(ds)
 if not ans:
  cap-=1;nd=0
  for i in range(len(ds)):
   ok,_=alloc([i])
   if ok:break
   nd+=1
  if nd==len(ds):cap-=1
  ret['omitted_site_options_closed_before_first_survivor']=nd
 ret['total_upper']=len(b)+cap;return ret
if __name__=='__main__':
 a=json.load(open('actual.json'));r=[]
 for i,x in enumerate(a):
  p=np.loadtxt('real_%d.csv'%(i+1),delimiter=',',skiprows=1)[:x['fixed']]
  v=screen(p);r.append(v);print(i+1,x['mixed'],v['total_upper'],v['round_min'],flush=True)
 pathlib.Path('saturation.json').write_text(json.dumps(r,indent=2)+'\n')
