import os,sys,hashlib,math,csv,json,ctypes as ct,collections
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
A=ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS');lib=ct.CDLL(str(Path('fast.so').resolve()));C=lib.compact;J=lib.join;C.restype=J.restype=ct.c_double;I=ct.c_int;D=ct.c_double;C.argtypes=[A,I];J.argtypes=[A,I,A,I,D,D];L=11.795;T=11.800790
def flip(p,k):
 v=p.copy()
 if k&1:v[:,[0,1]]=v[:,[1,0]];v[:,[2,3]]=v[:,[3,2]]
 if k&2:v[:,0]*=-1;v[:,2]*=-1
 if k&4:v[:,1]*=-1;v[:,3]*=-1
 return v
def out(p):return np.array([p[:,0],p[:,1],np.arctan2(p[:,3],p[:,2])]).T
def shape(v):
 h=.5*(np.abs(v[:,2])+np.abs(v[:,3]));return (v[:,:2]+h[:,None]).max(0), (v[:,:2]-h[:,None]).min(0)
def get(path):
 rs=collections.defaultdict(list)
 for r in csv.DictReader(open(path)):
  n=int(r['n'])
  if n in [123,124,125,126,128,129,130,131]:rs[n].append([float(r[k])for k in ('x','y','angle')])
  if n>131:break
 return {n:np.c_[v[:,:2]*(1+1e-6),np.cos(v[:,2]),np.sin(v[:,2])]for n,p in rs.items()for v in [np.array(p)]}
def build(src,ns):
 by=collections.defaultdict(dict)
 for n,p in src.items():
  for k in range(8):
   v=flip(p,k);z=(v[:,1]-v[:,1].min())/(v[:,1].ptp()if hasattr(v[:,1],'ptp') else np.ptp(v[:,1]))
   for a in [-.82,0,.82]:
    order=np.argsort(v[:,0]+a*((z>.33)&(z<.72)),kind='stable')
    for nc in ns:
     vv=np.ascontiguousarray(v[order[:nc]]);x0,y0=shape(vv);H=x0[1]-y0[1];p0=vv.copy();p0[:,1]-=y0[1]
     vert=flip(vv,1);H1=C(vert,nc);vv1=flip(vert,1)
     h=.5*(abs(p0[:,2])+abs(p0[:,3]));u=np.clip((p0[:,1]-h)/(H-2*h),0,1);opts=[('src',p0,H),('up',vv1,H1)]
     for bend in [-.025,0,.025]:
      v1=p0.copy()
      v1[:,1]=h+1e-6+(L-4e-6-2*h)*(u+bend*(1-np.abs(2*u-1)))
      opts.append(('trade'+str(bend),v1,L-1e-6))
     for mode,p1,h1 in opts:
      if h1>L-6e-7:continue
      # Two complementary registers (move up/down in unused target height).
      for reg in ((0,) if mode.startswith("trade") else (0,1)):
       q=p1.copy();q[:,1]+=.0000003+(L-h1-.0000006)*reg;w=C(q,nc);q=np.ascontiguousarray(q[np.argsort(-q[:,0])]);qq=q.copy();qq[:,2]*=-1
       # ONLY shortlist approximate duplicate profiles. Search is finite, not an arbitrary-shape upper.
       mark=tuple(np.round([w]+list(np.max(np.where(np.abs(q[:,1,None]-np.arange(.5,L,.5)[None,:])<.53,(q[:,0]+.5*(abs(q[:,2])+abs(q[:,3])))[:,None],0),axis=0)),5))
       if mark not in by[nc]:by[nc][mark]=(w,q,qq,[n,k,a,nc,mode,reg])
 out={}
 for nc,d in by.items():
  paths=sorted(d.values(),key=lambda z:z[0]);out[nc]=paths[:60]
  def pick(r):return sorted(d.items(),key=lambda t:(np.dot(t[0][1:],r),t[0][0]))[:2]
  for y in range(7):
   s=np.array([1. if (i//(2+y%3)+y)%3 else -.5 for i in range(len(next(iter(d)))-1)])
   for _,v in pick(s):
    if all(v is not a for a in out[nc]):out[nc].append(v)
 return out
def run(path):
 ns=range(53,75);src=get(path);db=build(src,ns);print('library',sum(map(len,db.values())),flush=True);R={}
 from slide import shift
 for goal in [126,127]:
  best={};count=0
  for i,V in db.items():
   j=goal-i
   if i>j or j not in db:continue
   for w,p,_,tag in V:
    for z,b,q,tt in db[j]:
     count+=1
     if w<L and z<L:
      for W in ([11.74264056] if goal==126 else [11.79499,11.80074]):
       key='sliding'+str(W)
       z1=shift(p,q,W,L)
       if z1 is None:continue
       if key in best:continue
       p3,b2,delta=z1
       all=np.vstack((p3,b2));hw,lo=shape(all);true=max(hw-lo);best[key]=[W,tag,tt,true,delta];np.savetxt(f'warp{goal}_{key}.csv',out(all),delimiter=',',header='x,y,angle',comments='',fmt='%.17g')

     for typ in ['straight','face']:
      val=w+z+3e-7 if typ=='straight' else J(p,i,q,j,max(w,z,10.5),best.get(typ,[100])[0]+1e-8)
      if typ in best and val>=best[typ][0]:continue
      b2=q.copy();b2[:,0]=val-b2[:,0];all=np.vstack((p,b2));hw,lo=shape(all);true=max(hw-lo);best[typ]=[val,tag,tt,true];np.savetxt(f'warp{goal}_{typ}.csv',out(all),delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
  R[goal]=dict(pairs=count,best=best);print(goal,R[goal],flush=True)
 Path('warpsearch.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':run(sys.argv[1])
