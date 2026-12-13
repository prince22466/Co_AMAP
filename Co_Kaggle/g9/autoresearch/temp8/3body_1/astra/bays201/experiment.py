"""Inverse construction: first prescribe all legal swept polygons of a vacancy graph; then choose the complement."""
import numpy as np,math,itertools,json,collections
from scipy.spatial import ConvexHull
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from pathlib import Path
xy=np.array([[0,0],[1,0],[2,0],[0,1],[1,1],[1,2]]);box=np.array([[a,b] for a,b in itertools.product([-.5,.5],repeat=2)]);E0=[(0,1),(1,2),(3,4),(4,5)];E1=E0+[(0,3),(1,4)];P=1.00002

def hull(p):return ConvexHull(p).equations
def bases(L,mode):
 a={'toy':.225,'wall':.44,'interior':-.31}[mode];c,s=math.cos(a),math.sin(a);r=np.array([[c,-s],[s,c]]);pos=P*xy@r.T;h=.5*(abs(s)+abs(c));pos-=pos.min(0);pos += [h+2e-6,h+2e-6] if mode!='interior' else [6.11,4.76];return a,pos,box@r.T

def reserve(pos,corn,edges):
 return [np.r_[pos[i]+corn,pos[j]+corn] for i,j in edges]
def solve_swap(edges):
 start=(0,1,2,3,4,-1);q=collections.deque([start]);seen={start:None};end=None
 while q:
  x=q.popleft();hole=x.index(-1)
  if x[4]==0:end=x;break
  for i,j in edges:
   if hole not in (i,j):continue
   y=list(x);y[i],y[j]=y[j],y[i];y=tuple(y)
   if y not in seen:seen[y]=x;q.append(y)
 route=[]
 while end is not None:route.append(list(end));end=seen[end]
 return route[::-1],len(seen)
def rows(L,poly,swap,phase,bias):
 pts=[];M=math.floor(L);span=L-M-.00004;outer=.50001
 for y in outer+phase*span+np.arange(M)*1.000001:
  seg=[(outer,L-outer)]
  for eq in poly:
   x,yc,b=eq[:,0],eq[:,1],eq[:,2]
   if swap:x,yc=yc,x
   B=-(yc*y+b)+1e-6;pos=x>1e-10;neg=x<-1e-10
   if np.any((~(neg|pos))&(B<0)):continue
   lo=max(B[neg]/x[neg]);hi=min(B[pos]/x[pos]);
   if lo>=hi:continue
   seg=[q for u,v in seg for q in [(u,min(v,lo)),(max(u,hi),v)] if q[0]<=q[1]]
  for l,r in seg:
   n=1+int((r-l)/1.000001);xx=l+bias*(r-l-(n-1)*1.000001)+np.arange(n)*1.000001;pts.extend((y,x,0.) if swap else (x,y,0.) for x in xx)
 return np.array(pts).reshape(-1,3)
def join(a,b):
 edges=np.max(np.abs(a[:,None,:2]-b[None,:,:2]),axis=2)<1.00000005;csr=csr_matrix(edges);mt=maximum_bipartite_matching(csr,perm_type='column');rev={v:i for i,v in enumerate(mt) if v>=0};l=set(np.where(mt<0)[0]);r=set();q=list(l)
 while q:
  i=q.pop()
  for j in np.flatnonzero(edges[i]):
   if mt[i]==j or j in r:continue
   r.add(j)
   if j in rev and rev[j] not in l:l.add(rev[j]);q.append(rev[j])
 out=np.r_[a[sorted(l)],b[[j for j in range(len(b)) if j not in r]]];assert len(out)==len(a)+len(b)-(mt>=0).sum();return out

def run():
 results=[]
 for mode in ['toy','wall','interior']:
  L=4.75 if mode=='toy' else 14.705;M=math.floor(L);a,p,v=bases(L,mode)
  for key,edges in [('split',E0),('shared',E1)]:
   sq=reserve(p,v,edges);en=[hull(s) for s in sq];forbid=[hull((s[:,None,:]+box).reshape(-1,2)) for s in sq];
   arms=[[rows(L,forbid,ij,ph,bi) for ph,bi in itertools.product([0,.5,1],[0.,.5,1.])] for ij in [False,True]];best=max((join(x,y) for x,y in itertools.product(*arms)),key=len);sockets=np.c_[p,np.repeat(a,6)];f=f'{mode}_{key}.csv';np.savetxt(f,np.r_[sockets[:5],best],delimiter=',',header='x,y,angle',comments='',fmt='%.17g');routes,states=solve_swap(edges)
   # Explicit shifted grid: retain strict-interior sites only, any true complement upright tile could use none of these.
   pts=np.array(list(itertools.product(range(M),repeat=2)));bmax=0;arg=[]
   for fx,fy in itertools.product(np.linspace((L-M)+.0001,.9999,21),repeat=2):
    g=pts+[fx,fy];hit=np.any(np.array([(g@A[:,:2].T+A[:,2]<-1e-7).all(1) for A in en]),0);bc=int(hit.sum());
    if bc>bmax:bmax=bc;arg=[fx,fy]
   if routes:
    # The complement must clear the *entire* protected sweep, not just the six centers. A unit
    # square center outside all Minkowski sums satisfies this; check identical saved coordinates independently later.
    swept_margin=min(float(np.min(np.max(best[:,:2]@A[:,:2].T+A[:,2],axis=1))) for A in forbid)
   else:swept_margin=None
   results.append(dict(mode=mode,arm=key,n=len(best)+5,best_h=max(map(len,arms[0])),best_v=max(map(len,arms[1])),upright=len(best),grid_origin=arg,strict_buried_sites=bmax,cap=M*M-bmax+5,route=routes,bfs_discovered=states,sweep_margin=swept_margin,file=f))
 Path('result.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':run()
