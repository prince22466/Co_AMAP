import os,csv,json,math,sys,itertools,time,pathlib
from collections import Counter
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shared import matrix,checks
P=1.000012;L=10.6055
def clique(q,seconds):
 n=len(q)
 if not n:return [],True,0
 if n>3200:raise ValueError(f'{n} candidates exceeds declared per component budget')
 conf=np.zeros((n,n),bool)
 for i in range(0,n,80):conf[i:i+80]=matrix(q[i:i+80],q)<=2e-7
 P=(1<<n)-1;nb=[int.from_bytes(np.packbits(~r,bitorder='little').tobytes(),'little') for r in conf]
 best=[];start=time.monotonic();nodes=0
 # multiple legal greedy bounds, including axis-first to enforce no density drop from held-out directions.
 for key in [np.lexsort((q[:,0],q[:,1],abs(q[:,2]))),np.lexsort((q[:,1],q[:,0],abs(q[:,2]))),np.argsort(conf.sum(1))]:
  ids=[];mask=P
  for i0 in key:
   i=int(i0)
   if mask>>i&1:ids.append(i);mask&=nb[i]
  if len(ids)>len(best):best=ids
 def visit(mask,path):
  nonlocal nodes,best
  nodes+=1
  if len(path)>len(best):best=path.copy()
  if nodes%30==0 and time.monotonic()-start>seconds:raise TimeoutError
  rem=mask;vs=[];bs=[];k=0
  while rem:
   k+=1;avail=rem
   while avail:
    v=avail&(-avail);i=v.bit_length()-1;vs.append(i);bs.append(k);rem^=v;avail&=~(v|nb[i])
  for i,b in zip(vs[::-1],bs[::-1]):
   if b+len(path)<=len(best):return
   visit(mask&nb[i],path+[i]);mask&=~(1<<i)
 try:visit(P,[]);done=True
 except TimeoutError:done=False
 return best,done,nodes
def source(path,n):
 z=[]
 for r in csv.DictReader(open(path)):
  k=int(r['n'])
  if k>n:break
  if k==n:z.append([float(r[a]) for a in ('x','y','angle')])
 p=np.array(z);assert len(p)==n;theta=np.remainder(p[:,2],np.pi/2);p[:,2]=np.where(abs(theta-math.pi/4)<1e-8,math.pi/4,0)
 p[:,:2]*=P;half=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))/2
 p[:,:2]-=np.min(p[:,:2]-half[:,None],axis=0);p[:,:2]+=1e-6
 return p
def cut(p,box,profile):
 h=(abs(np.sin(p[:,2]))+abs(np.cos(p[:,2])))/2
 maxxy=np.max(p[:,:2]+h[:,None],axis=0); ds=box-maxxy-1e-6
 # The local crack on each side of the junction may choose its own level; up to four independent levels.
 u,v,s,t=profile;x,y=p[:,:2].T;right=x>u+s*(y>v);up=y>v+t*(x>u)
 b=p.copy();b[:,:2]+=np.c_[ds[0]*right,ds[1]*up];return b,(right+2*up).astype(int),ds
def tile_pool(b,id,box,axis_only=False):
 # Continue rows/diagonals from EACH displaced fragment. Poses are not an external catalogue.
 # Disconnected pieces can select different row phases at the two cracks.
 kset={}
 def put(x,y,a):
  key=tuple(np.round([x,y,a],7));kset.setdefault(key,[x,y,a])
 for q in range(4):
  for theta in (0,math.pi/4):
   anc=b[(id==q)&(abs(b[:,2]-theta)<1e-8)]
   if not len(anc) or axis_only and theta:continue
   c,s=math.cos(theta),math.sin(theta);U=np.array([c,s]);V=np.array([-s,c])
   for v in anc:
    for m,n in itertools.product(range(-3,4),repeat=2):
     if m==n==0:continue
     xy=v[:2]+P*(m*U+n*V);put(*xy,theta)
   # Independent tangential shifts on the two orthogonal tracks of this grain.
   for v in anc:
    for vec in (U,V):
     for i in [-2,-1,1,2]:
      for ph in [-.46,-.23,.23,.46]:
       xy=v[:2]+P*(i+ph)*vec;put(*xy,theta)
 # Orthogonal crossing inferred from walls; add nominal axis and corner-to-corner
 # crystal continuations with opposite-side phase, even when no existing edge survives.
 for a in ([0] if axis_only else [0,math.pi/4]):
  c,s=math.cos(a),math.sin(a);U=np.array([c,s]);V=np.array([-s,c]);hw=(abs(c)+abs(s))*.5+3e-6
  for x,y in itertools.product([hw,box-hw,box/2],repeat=2):
   for j,k in itertools.product(range(-11,12),repeat=2):
    v=np.array([x,y])+P*(j*U+k*V);put(*v,a)
 q=np.array(list(kset.values()));hw=(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))*.5
 q=q[(np.min(np.minimum(q[:,:2],box-q[:,:2]),axis=1)>=hw+5e-7)]
 out=[]
 for i in range(0,len(q),100):
  z=q[i:i+100];out.extend(z[matrix(z,b).min(1)>3e-7])
 return np.array(out).reshape(-1,3)
def solve(q):
 n=len(q)
 if not n:return [],[]
 # Exact decomposition of finite site selection; only near pairs can actually conflict.
 E=np.zeros((n,n),bool)
 for i in range(0,n,60):E[i:i+60]=matrix(q[i:i+60],q)<2e-7
 nc,id=connected_components(csr_matrix(E),directed=False);out=[];stat=[]
 for k in range(nc):
  ix=np.flatnonzero(id==k);cl,done,nd=clique(q[ix],.65);out.extend(ix[cl]);stat.append([len(ix),len(cl),done])
 return out,stat
def run(p,box,profile,ident):
 b,id,ds=cut(p,box,profile)
 # Hard full-skeleton gate; save no counts from intersecting quadrants.
 m=matrix(b,b);np.fill_diagonal(m,np.inf)
 if m.min() < 1e-7:return dict(profile=profile,gate='intersecting source pieces',gap=float(m.min()))
 c=checks(b);assert all(v['reason']=='ok' for v in c.values())
 q=tile_pool(b,id,box);ix,st=solve(q);axis=np.flatnonzero(q[:,2]==0);ai,az=solve(q[axis]);best=q[ix]
 # Same exact kernel and sources, axis-only ablation. If wider catalogue times out use axis incumbent.
 if len(ai)>len(best):best=q[axis[ai]]
 z=np.vstack([b,best]);chk=checks(z);assert all(v['reason']=='ok' and float(v['side'])<=box+1e-8 for v in chk.values()),chk
 np.savetxt(ident+'.csv',z,delimiter=',',header='x,y,angle',comments='',fmt='%.16g')
 return dict(profile=profile,gate='valid',quadrants=np.bincount(id,minlength=4).tolist(),fixed=len(b),shift=ds.tolist(),nsites=len(q),infills=len(best),tilted_infill=int(np.sum(best[:,2]>0)),axis_infill=len(ai),components=st,axis_components=az,total=len(z),routes=chk)
def main(arg):
 if arg=='toy':
  p=np.array([[.500002+P*i,.500002+P*j,0] for i,j in itertools.product(range(3),repeat=2)])
  r=run(p,4.00012,[1.6,1.6,0,0],'toy');print(r,flush=True);assert r['total']==16
  pathlib.Path('toy.json').write_text(json.dumps(r,indent=2)+'\n');return
 p=source(arg,82);profiles=[[4.7,4.7,0,0],[4.3,4.3,1.0,1.0],[4.3,4.7,1.0,-1.0],[3.75,5.25,1.25,-1.25],[5.25,3.75,-1.25,1.25],[3.5,4.5,1.5,0],[4.5,3.5,0,1.5]];stats=[]
 for i,pr in enumerate(profiles):
  r=run(p,L,pr,'cross'+str(i));stats.append(r);print(i,r['gate'],r.get('nsites'),r.get('axis_infill'),r.get('total'),r.get('tilted_infill'),flush=True)
 pathlib.Path('actual.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
