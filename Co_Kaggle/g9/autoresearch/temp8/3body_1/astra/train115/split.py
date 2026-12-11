"""Finite case split over selected rows' continuous phases; all other rows retain the complete interval."""
from bound import *
from functools import lru_cache
def run():
 a,b,pa,pb=cases['counter'];L=10.98;bins=[(0.,1.),(0.,.5),(.5,1.)]
 AA=np.arange(3);ast=[thresholds(np.deg2rad(a),L,0,pa,z) for z in bins];bst=[thresholds(np.deg2rad(b),L,1,pb,z) for z in bins]
 ar=np.array([v[0] for v in ast[0]]);br=np.array([v[0] for v in bst[0]]);keys=[(0,int(j)) for j in np.unique(ar)]+[(1,int(j)) for j in np.unique(br)]
 va=np.array([[v[5]>-20 for v in k] for k in ast]);vb=np.array([[v[5]>-20 for v in k] for k in bst])
 mmap=np.array([[[[clash(x,y)>1e-8 for y in B] for x in A] for B in bst] for A in ast])
 na=np.arange(len(ar));nb=np.arange(len(br));gg=na[:,None],nb[None,:]
 @lru_cache(None)
 def ub(chosen):
  ar0=np.zeros(len(ar),int);br0=np.zeros(len(br),int)
  for ix,opt in chosen:
   bk,rr=keys[ix]
   if bk:br0[br==rr]=opt
   else:ar0[ar==rr]=opt
  av=va[ar0,na];bv=vb[br0,nb];G=mmap[ar0[:,None],br0[None,:],gg[0],gg[1]][av,:][:,bv];match=maximum_bipartite_matching(sparse.csr_matrix(G),perm_type='column')
  return int(av.sum()+bv.sum()-(match>=0).sum())
 def walk(m,depth):
  u=ub(m)
  if u<115 or depth>=6:return {'cap':u}
  av=[ix for ix in range(len(keys)) if ix not in [q[0] for q in m]]
  sc=[]
  for ix in av:
   vals=[ub(tuple(sorted(m+((ix,r),)))) for r in (1,2)]
   sc.append((max(vals),sum(vals),ix))
  _,_,ix=min(sc);left=walk(tuple(sorted(m+((ix,1),))),depth+1);right=walk(tuple(sorted(m+((ix,2),))),depth+1)
  return {'cap':max(left['cap'],right['cap']),'key':keys[ix],'low':left,'high':right}
 tree=walk((),0);print('continuous split cap',tree['cap'],'diff states',ub.cache_info());Path('split_receipt.json').write_text(json.dumps(tree,indent=2))
if __name__=='__main__':run()
