import numpy as np
S=1000000
def hull(rects):
 # Convex hull of all rectangle corners via monotone chain on integers. For a finite
 # set of corners a farthest point from a fixed corner exists among these hull vertices.
 corners=np.vstack([rects[:,(i,j)] for i,j in [(0,1),(0,3),(2,1),(2,3)]]); pts=sorted({tuple(map(int,p)) for p in corners})
 def chain(p):
  h=[]
  for u in p:
   while len(h)>=2:
    a,b=h[-2:]
    if (b[0]-a[0])*(u[1]-a[1])-(b[1]-a[1])*(u[0]-a[0])>0:break
    h.pop()
   h.append(u)
  return h
 return np.array(chain(pts)[:-1]+chain(pts[::-1])[:-1] if len(pts)>1 else pts,dtype=np.int64)
def ac(ds,sep=S):
 # Synchronous rounds, independent of the original graph-based/asynchronous check.
 cur=ds;trace=[]
 for _ in range(100):
  sizes=list(map(len,cur));trace.append(sizes)
  if min(sizes)==0:return False,trace
  hs=[hull(r) for r in cur];nxt=[]
  for i,rt in enumerate(cur):
   r=rt
   for j,h in enumerate(hs):
    if i==j:continue
    # max of distance to all corners of j, using the farthest corner of each rectangle i.
    g=np.maximum(abs(r[:,None,:2]-h),abs(r[:,None,2:]-h));support=np.max(np.sum(g*g,axis=2),axis=1)>=sep**2;r=r[support]
    if not len(r):break
   nxt.append(r)
  if list(map(len,nxt))==sizes:return True,trace
  cur=nxt
 raise RuntimeError('arc consistency resource limit')
