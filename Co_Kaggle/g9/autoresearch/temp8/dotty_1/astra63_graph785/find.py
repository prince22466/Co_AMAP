"""Generate clique-cover witnesses. The numerical LP is used solely to suggest weights."""
from verify import raw,verify
import numpy as np,sys,time
from pathlib import Path
p=np.array(raw,dtype=float);t=p[:,2]
W=27.5091626
def spread(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))

from collections import Counter
from itertools import product
from scipy.spatial import cKDTree
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

P=p[:,:2].copy()
P-=np.min(P-spread(t)[:,None],axis=0)
origins=np.array([[0,0],[1,0],[0,1],[1,1]])
def graph(guard,wgate,disk):
 q=P[:,None,:]-origins[None,:,:]
 ok=np.max(abs(q-W/2),axis=2)+(.5 if disk else spread(t)[:,None])<=W/2+wgate
 labels,s=np.where(ok);Q=q[labels,s]
 a=t[labels];I,J=cKDTree(Q).query_pairs(1.5,output_type='ndarray').T
 d=Q[J]-Q[I]
 A=np.c_[a[I],a[J]]
 g=np.maximum(abs(d[:,0,None]*np.cos(A)+d[:,1,None]*np.sin(A)),abs(d[:,0,None]*np.sin(A)-d[:,1,None]*np.cos(A))).max(axis=1)-.5-spread(a[I]-a[J])
 e=((np.linalg.norm(d,axis=1)<guard) if disk else (g < -guard))|(labels[I]==labels[J])
 i,j=I[e],J[e]
 N=len(Q)
 adj=[set()for _ in range(N)]
 for x,y in zip(i,j):
  adj[x].add(int(y));adj[y].add(int(x))
 return N,adj,labels,s,Q
def cliques(adj):
 def bk(inc,P,X):
  if not P and not X:yield inc;return
  u=max(P|X,key=lambda j:len(P&adj[j]))
  for c in sorted(P-adj[u]):
   yield from bk(inc+[c],P&adj[c],X&adj[c])
   P.remove(c);X.add(c)
 yield from bk([],set(range(len(adj))),set())
def frac(N,C,pr=True):
 row=np.repeat(np.arange(len(C)),[len(c)for c in C])
 col=np.array([v for c in C for v in c])
 B=coo_matrix((np.ones(len(row)),(row,col)),shape=(len(C),N)).tocsr()
 T=linprog(-np.ones(N),A_ub=B,b_ub=np.ones(len(C)),bounds=(0,None),method='highs',options={'threads':1,'presolve':True})
 if pr:print(T.message,-T.fun,Counter(np.round(T.x,4)).most_common(10),'weights',Counter(np.round(-T.ineqlin.marginals,4)).most_common(10))
 return B,T

def propose(out):
 out.mkdir(parents=True,exist_ok=True)
 for name,a,b,den in [('partition',.18,.18,1),('half',.25,.18,2),('disk',.997,.0015,1)]:
  N,adj,lab,sh,Q=graph(a,b,name=='disk')
  C=list(cliques(adj));M,T=frac(N,C,False)
  print(name,N,sum(map(len,adj))//2,len(C),-T.fun)
  with (out/(name+'.txt')).open('w')as f:
   for c,w in zip(C,-T.ineqlin.marginals):
    weight=round(den*w)
    if weight>0:print(weight,*sorted(4*lab[v]+sh[v]for v in c),file=f)
 verify(out,write=True)
if __name__=='__main__':propose(Path(sys.argv[1]))

