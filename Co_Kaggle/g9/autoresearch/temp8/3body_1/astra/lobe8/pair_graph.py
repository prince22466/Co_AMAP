import os,sys,time,json,math,pathlib,itertools
import numpy as np
from verify import S,outer,raw,setup,need
def masks(ds,compatible=None):
 edges={}
 for i,a in enumerate(ds):
  for j,b in enumerate(ds[:i]):
   if compatible is None:
    g=np.maximum(a[:,None,2:4]-b[None,:,:2],b[None,:,2:4]-a[:,None,:2]);ok=np.sum(g*g,axis=2)>=S*S
   else:ok=compatible(a,b)
   if ok.all():continue
   def m(ar): return [int.from_bytes(w.tobytes(),'little') for w in np.packbits(ar,axis=1,bitorder='little')]
   edges[i,j]=m(ok);edges[j,i]=m(ok.T)
 return edges
def ids(x):
 while x:
  u=x&(-x);yield u.bit_length()-1;x^=u
def dfs(ds,edges,limit=15):
 t=time.monotonic();nodes=0
 def prop(v):
  Q=list(edges)
  while Q:
   i,j=Q.pop();e=edges[i,j];u=v[i];new=0
   for k in ids(u):
    if e[k]&v[j]:new|=1<<k
   if new!=u:
    if new==0:return None
    v[i]=new;Q.extend((k,i) for k in range(len(ds)) if k!=j and (k,i) in edges)
  return v
 root=prop([(1<<len(q))-1 for q in ds]);rootn=[v.bit_count() for v in root] if root else []
 def work(v):
  nonlocal nodes
  nodes+=1
  if nodes%25==0 and time.monotonic()-t>limit:raise TimeoutError
  if not v:return None
  n=[(k.bit_count(),i) for i,k in enumerate(v) if k.bit_count()>1]
  if not n:return [k.bit_length()-1 for k in v]
  _,i=min(n);k=v[i]
  for a in ids(k):
   c=v.copy();c[i]=1<<a;res=work(prop(c))
   if res is not None:return res
  return None
 try:res=work(root);out='SAT' if res is not None else 'UNSAT'
 except TimeoutError:out='timeout';res=None
 return dict(status=out,nodes=nodes,rootn=rootn,selected=res)
def main():
 ds,b=setup(outer(raw('actual109.csv')[:83]));out=[]
 for i in [2,3]:
  E=masks(ds[i]);r=dfs(ds[i],E)
  need(r['status']=='UNSAT','pair graph did not close');out.append(dict(index=i,cells=list(map(len,ds[i])),neighbors=len(E),result=r))
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
