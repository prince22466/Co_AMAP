import os,sys,math,itertools,json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
D=.74;L=6+D;f=[2,2,2,4,4,4]
def base():
 p=[(i+.5+D*(i>=f[j]),j+.5+D*(j>=f[i]),0)for i,j in itertools.product(range(6),repeat=2)]
 return np.array(p+[(i+D/2,i+D/2,np.pi/4)for i in [2,4]])
def sep(p,q):
 x,y,a=p;u,v,b=q;dx=x-u;dy=y-v;ca=np.cos(a);sa=np.sin(a);cb=np.cos(b);sb=np.sin(b);r=(1+np.abs(ca*cb+sa*sb)+np.abs(ca*sb-sa*cb))/2
 return np.maximum.reduce([np.abs(ca*dx+sa*dy),np.abs(-sa*dx+ca*dy),np.abs(cb*dx+sb*dy),np.abs(-sb*dx+cb*dy)])-r
def start(o):
 p=base();k=[6*i+j for i in [2,3]for j in [2,3]];kk=[i for i in range(len(p))if i not in k];bad=[(i,j,sep(p[i],p[j])) for i,j in itertools.combinations(range(len(p)),2)if sep(p[i],p[j])< -1e-10]
 assert len(bad)==1
 j=dict(released=k,positive=[36,37],total_hypothesis=38,conflicts=bad,unrepaired_legal_after_one_deletion=37,all_exterior=kk,positive_min_clearance_to_noncore=min(sep(p[i],p[j])for i in [36,37]for j in kk if i!=j),delta=D)
 (o/'seed.json').write_text(json.dumps(j,indent=2));print(j)
def relax(o,N):
 q=base();delids=[6*i+j for i in [2,3]for j in [2,3]];q=np.delete(q,delids,axis=0);h=(L-1)/N;v=.5+(np.arange(N)+.5)*h;xx,yy=np.meshgrid(v,v,indexing='ij');P=np.stack([xx.ravel(),yy.ravel()],1);keep=np.ones(len(P),bool)
 # Exact in final checker via rational grid; only explore which enclosure is worth verifying.
 for x,y,a in q:
  if a==0:
   d=np.hypot(np.maximum(abs(P[:,0]-x)+h/2-.5,0),np.maximum(abs(P[:,1]-y)+h/2-.5,0))
  else:
   dx=P[:,0]-x;dy=P[:,1]-y;cc=np.cos(a);ss=np.sin(a)
   d=np.hypot(np.maximum(abs(cc*dx+ss*dy)+.5*h*(abs(cc)+abs(ss))-.5,0),np.maximum(abs(-ss*dx+cc*dy)+.5*h*(abs(cc)+abs(ss))-.5,0))
  keep&=d>=.5-1e-10
 P=P[keep];print('cells',N,len(P),P.min(0),P.max(0))
 # Greedy coloring (coordinate-agnostic relaxation); geometric cells in each color pairwise maximum distance <1.
 nn=list(map(set,cKDTree(P).query_ball_point(P,1-np.sqrt(2)*h-1.e-8)));alls=set(range(len(P)))
 def F(ids,al):
  if len(al)==4:return al
  if len(ids)<4-len(al):return None
  while len(ids)>=4-len(al):
   x=ids.pop();h=F(ids-nn[x],al+[x])
   if h:return h
  return None
 test=F(alls,[]);print('four disc cells potential',P[test] if test else None)
 return P,h
if __name__=='__main__':o=Path(sys.argv[1]);start(o);relax(o,80)
