"""One strict fixed-host patch comparison, with a pose-hidden nine-tile replant."""
import csv,sys,math,json,hashlib,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
from scipy.spatial.distance import cdist
from transfer import read,length
from choose import align
from cavity import vertices,half
from pilot import margin
from transfer_patch import serialize,verify,group
from packing import component
from proof import domain
from area import run as area_bound
K=9;L=7.822675;UNIT=1.00000008
def js(fn,obj):fn.write_text(json.dumps(obj,indent=2))
def fp(p):return [tuple(F(format(t,'.16g')) for t in r) for r in p]
def stationary(q,src):return np.array([a for i,a in enumerate(src) if i not in q])
def v20(q,out,name):
 b=serialize(q);(out/name).write_bytes(b);r=verify(b,len(q));assert all(z['reason']=='ok' for z in r.values()),r
 return dict(file=name,n=len(q),sha256=hashlib.sha256(b).hexdigest(),v20=r)
def gridpatch(p,L):
 # Known grid's local Voronoi covering radius: exact squared obstacle distance of a
 # radius-.5 disk, relaxed by cell circumradius. Selection diagnostic, never exclusion.
 dr=.10;n=math.ceil(L/dr);z=(np.arange(n)+.5)*dr;X,Y=np.meshgrid(z,z,indexing='ij')
 blockers=np.zeros(X.shape,dtype='uint64');rad=dr/2**.5
 for i,(x,y,a) in enumerate(p):
  dx=X-x;dy=Y-y;c=np.cos(a);s=np.sin(a);u=np.maximum(0,abs(c*dx+s*dy)-.5);v=np.maximum(0,abs(c*dy-s*dx)-.5)
  blockers[u*u+v*v<(.5-rad-1e-8)**2]|=np.uint64(1<<i)
 walls=(X>=.5-dr/2)&(Y>=.5-dr/2)&(X<=L-.5+dr/2)&(Y<=L-.5+dr/2)
 ds=cdist(p[:,:2],p[:,:2]);P=set()
 for th in [0,np.pi/4,np.pi/2,3*np.pi/4]:
  t=np.array([np.cos(th),np.sin(th)]);s=np.roll(t,1)*[-1,1]
  for origin in p[:,:2]:
   for w in [1,2.1,4.0]:
    h=(p[:,:2]-origin);cost=(h@t)**2+(w*(h@s))**2
    sel={int(cost.argmin())}
    while len(sel)<K:
     cand=np.flatnonzero((ds[:,list(sel)]<1.53).any(1)&np.array([j not in sel for j in range(len(p))]));sel.add(int(cand[cost[cand].argmin()]))
    P.add(tuple(sorted(sel)))
 rec=[]
 for ids in sorted(P):
  mask=np.uint64(sum(1<<i for i in ids));alive=((blockers&~mask)==0)&walls
  # Candidate center-space area is determined before ANY placement search.
  nfree=int(alive.sum());comps=sorted(np.bincount(ndimage.label(alive,np.ones((3,3)))[0].ravel())[1:].tolist(),reverse=True)
  rec.append(dict(ids=ids,cells=nfree,components=comps))
 guided=max(rec,key=lambda k:k['cells']);decoy=np.random.default_rng(535241).choice([r for r in rec if not set(r['ids'])&set(guided['ids'])])
 return dict(patches=len(rec),pitch=dr,no_deletion_surviving_cells=int(((blockers==0)&walls).sum()),guided=guided,random=decoy)
def filterq(q,ext,L):
 if not len(q):return np.empty((0,3))
 q=np.asarray(q);h=half(q[:,2,None]);q=q[((q[:,:2]-h>=-7e-10)&(q[:,:2]+h<=L+7e-10)).all(1)]
 if not len(q):return q
 e=cKDTree(q[:,:2]).sparse_distance_matrix(cKDTree(ext[:,:2]),math.sqrt(2)+1e-7,output_type='ndarray')
 if not len(e):return q
 i,j=e['i'],e['j'];ok=np.ones(len(q),bool);ok[i[margin(q[i],ext[j]) < -7e-10]]=False
 return q[ok]
def uniq(q):
 if not len(q):return np.empty((0,3))
 q=np.array(q);return q[np.sort(np.unique(np.round(q*1e7).astype(np.int64),axis=0,return_index=True)[1])]
def bank(ext,L,ang):
 a=np.deg2rad(ang);V,t=vertices(ext,a,L,pad=0.);V=V[t==-1];B=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
 if len(V)==0:return np.empty((0,3)),[]
 V=uniq(np.c_[V,np.full(len(V),a)])[:,:2];R=np.arange(-6,7);ix,iy=np.meshgrid(R,R);offs=np.c_[ix.ravel(),iy.ravel()]@B*UNIT
 P=[];hashes=set()
 for v in V:
  q=np.c_[v+offs,np.full(len(offs),a)];q=filterq(q,ext,L)
  if not len(q):continue
  key=tuple(map(tuple, np.unique(np.round(q[:,:2]*1e5).astype(int),axis=0)))
  if key in hashes:continue
  hashes.add(key);P.append(q)
 P.sort(key=lambda q:-len(q))
 return np.c_[V,np.full(len(V),a)],P
def clique(q):
 n=len(q)
 if not n:return [],dict(n=0,lower=0,upper=0,timeout=False,nodes=0)
 e=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray');adj=np.ones((n,n),dtype=bool);np.fill_diagonal(adj,False)
 if len(e):
  i,j=e.T;bad=margin(q[i],q[j])< -7e-10;adj[i[bad],j[bad]]=adj[j[bad],i[bad]]=False
 order=np.argsort(adj.sum(1),kind='stable');A=adj[np.ix_(order,order)]
 W=[int.from_bytes(b.tobytes(),'little') for b in np.packbits(A,axis=1,bitorder='little')]
 best,upper,timeout,nodes=component(W,1.1);return order[best],dict(n=n,lower=len(best),upper=upper,timeout=timeout,nodes=nodes)
def far(q,k):
 if len(q)<=k:return q
 chosen=[0];dist=np.full(len(q),1e20)
 for _ in range(k-1):
  d=np.linalg.norm(q[:,:2]-q[chosen[-1],:2],axis=1);dist=np.minimum(dist,d);chosen.append(int(dist.argmax()))
 return q[chosen]
def explore(ext,L,old):
 # Removed poses used ONLY for an explicit no-move baseline, not to generate candidate banks.
 angles=[0,45,15,75,30,60,22.5,67.5];D=[bank(ext,L,a) for a in angles]
 pairs=[(0,j) for j in range(1,len(D))]+[(1,j) for j in range(2,len(D))]+[(2,3),(4,5),(6,7)]
 rows=[];best=[];selpool=None;sidx=None
 for i,j in pairs:
  u,pu=D[i];v,pv=D[j]
  for r in [0,1]:
   pieces=[far(u,24),far(v,24)]+pu[r*3:r*3+3]+pv[r*3:r*3+3]
   q=uniq(np.vstack([s for s in pieces if len(s)]));idx,res=clique(q)
   rows.append(dict(angles=[angles[i],angles[j]],layer=r,**res))
   if len(idx)>len(best):best=q[idx];selpool=q;sidx=idx
 return best,dict(angle_degrees=angles,layer_phase_bank_counts=[len(b) for _,b in D],trials=rows,best_indices=sidx.tolist()),selpool
def fixture():
 L=5.13;h=.52;pitch=1.021;empty={(i,j) for i in [1,2,3,4] for j in [1]}|{(i,2) for i in [1,2,3]}|{(1,3),(2,3)}
 ext=np.array([[h+i*pitch,h+j*pitch,0.] for i in range(5) for j in range(5) if (i,j) not in empty]);old=np.array([[h+i*pitch,h+j*pitch,0.] for i,j in sorted(empty) if j!=1]+[[x,h+pitch,0.008] for x in [1.73,2.94,4.17]])
 return L,ext,old
def solve1(ext,old,L,tag,out):
 best,r,pool=explore(ext,L,old);r['exterior']=v20(ext,out,tag+'_exterior.csv');r['counts']=[len(old),len(best)];r['pool_file']=tag+'_pool.csv';(out/r['pool_file']).write_bytes(serialize(pool))
 q=np.vstack((ext,best));q[:,:2]*=1+3e-9;r['best']=v20(q,out,tag+'_best.csv');r['target_fit']=max(float(z['side']) for z in r['best']['v20'].values())<L+6e-8
 print(tag,'count',r['counts'],'pool',len(pool),'graphs',len(r['trials']),'best',length(q),flush=True)
 return r
def main(src,out):
 out.mkdir(parents=True,exist_ok=True)
 if sys.argv[3]=='fixture':
  LL,ext,old=fixture();v20(np.vstack((ext,old)),out,'fixture_start.csv')
  f=fp(np.vstack((ext,old)));z,cs,masks,*_=domain(f,5130000,15000,24);v=sum(np.count_nonzero(m) for m in masks);assert v==0,v
  r=solve1(ext,old,LL,'fixture',out);r['all_angle_fixed_intact_remaining_center_angle_cells']=int(v);assert r['counts'][1]>=9;r['target_side']=LL;js(out/'fixture.json',r);return
 assert (out/'fixture.json').exists()
 p=align(read(src,[52])[52]);p[:,:2]=p[:,:2]*(1+5e-8)+.0001
 if sys.argv[3]=='prepare':
  g=gridpatch(p,L);g.update(side=L,source_sha=hashlib.sha256(src.read_bytes()).hexdigest());js(out/'selection.json',g);v20(p,out,'registered_52.csv');return
 g=json.loads((out/'selection.json').read_text())
 tag=sys.argv[3];chosen=g[tag]['ids'];ext=stationary(chosen,p);old=p[list(chosen)];r=solve1(ext,old,L,tag,out)
 # Exact-decimal trig, continuum pose/footprint area bound of the fixed box. Independently validate old poses as positive controls.
 r['all_bearing_footprint_bound']=area_bound(fp(ext),math.ceil((L+1e-7)*1e6),15000,36,None,fp(old))
 js(out/(tag+'.json'),r)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
