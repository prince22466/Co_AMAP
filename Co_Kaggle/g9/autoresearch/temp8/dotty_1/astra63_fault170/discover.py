"""Recreate the three finite physical UV stamps used by run.py."""
from .run import np,cKDTree,sat_pairs,verts,S,T,host,modes,R,uv2x,process_time,tick
def valid(A,H,tol=1.e-10):
    F=cKDTree(A[:,:2]).sparse_distance_matrix(cKDTree(H[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
    g=sat_pairs(A,H,F.row,F.col)
    keep=np.ones(len(A),bool)
    keep[F.row[g<-tol]]=False
    v=verts(A);keep&=np.minimum(v,[S,T]-v).min((1,2))>=-tol
    return keep
def graph(P):
 T=cKDTree(P[:,:2])
 bad=np.zeros((len(P),len(P)),bool)
 for k in range(0,len(P),128):
  U=cKDTree(P[k:k+128,:2]).sparse_distance_matrix(T,1.415,output_type='coo_matrix')
  i,j=U.row+k,U.col
  m=i<j;i=i[m];j=j[m]
  e=sat_pairs(P,P,i,j)<-1.e-10
  i=i[e];j=j[e]
  bad[i,j]=bad[j,i]=True
 return bad
def bits(v):
 while v:
  x=v&-v
  yield x.bit_length()-1
  v-=x
def bv(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def best(B,cap=30000):
 n=len(B);G=~B.copy();np.fill_diagonal(G,False)
 order=np.argsort(G.sum(1),kind='stable')
 G=[bv(w)for w in G[np.ix_(order,order)]]
 best=[];nodes=0
 def rec(P,t):
  nonlocal nodes,best
  nodes+=1
  if nodes>cap:return
  rem=P;C=[]
  while rem:
   Q=rem;col=0
   while Q:
    x=Q&-Q;v=x.bit_length()-1
    Q&=~G[v];Q^=x;rem^=x;col|=x
   C.append(col)
  while C and len(t)+len(C)>len(best):
   for j in bits(C.pop()):
    if len(t)+1>len(best):best=t+[j]
    if P&G[j]:rec(P&G[j],t+[j])
    P^=1<<j
 rec((1<<n)-1,[])
 return order[best],nodes
def grid(P):
 n=len(P)
 # exact finite SAT using only the menu's registered bearings
 c=np.cos(P[:,2]);s=np.sin(P[:,2]);x,y=P[:,:2].T
 G=[]
 for k in range(0,n,128):
  X,Y=x[k:k+128,None]-x,y[k:k+128,None]-y
  u,v=c[k:k+128,None],s[k:k+128,None]
  H=.5*(1+abs(u*c+v*s)+abs(v*c-u*s))
  ok=np.maximum(np.maximum(abs(u*X+v*Y),abs(-v*X+u*Y)),np.maximum(abs(c*X+s*Y),abs(-s*X+c*Y)))>=H-1.e-10
  G.extend(map(bv,ok))
 return G
def dominate(G):
 keep=[];parent=np.full(len(G),-1)
 for i in sorted(range(len(G)),key=lambda i:-G[i].bit_count()):
  for j in keep:
   if not G[i]&~G[j]:parent[i]=j;break
  else:keep.append(i)
 return keep,parent
def uvgrid(H,d=.1,offset=(0,0)):
    x,y=np.meshgrid(np.arange(2,7,d)+offset[0],np.arange(-3,4,d)+offset[1])
    raw=uv2x(np.c_[x.ravel(),y.ravel()])
    return raw[valid(raw,H)]
def solve(P):
    K,parent=dominate(grid(P))
    I,nodes=best(graph(P[K]))
    return P[np.array(K)[I]],len(K),nodes

def discover():
 for mode,stamp in modes.items():
    P=uvgrid(host(mode),.1)
    z,k,n=solve(P)
    uv=np.rint(z[:,:2]@R*10).astype(int)
    print(mode,len(P),k,n,uv)
    assert n<30000 and set(map(tuple,uv))==set(map(tuple,stamp))
 print('discovery cpu s',process_time()-tick)
if __name__=='__main__':discover()

