from pathlib import Path
import numpy as np,sys,json,hashlib,itertools,heapq
from scipy.spatial import cKDTree,ConvexHull
from transfer import read,length
from choose import align
from cavity import half
from refit import separating_axes
from transfer_patch import serialize,verify,group
from decimal import Decimal as DD
H=Path(__file__).parent
def fold(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def frame(a):return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
def verts(p):
 t=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]]);c=np.cos(p[:,2]);s=np.sin(p[:,2]);out=np.empty((len(p),4,2));out[:,:,0]=p[:,0,None]+c[:,None]*t[:,0]-s[:,None]*t[:,1];out[:,:,1]=p[:,1,None]+s[:,None]*t[:,0]+c[:,None]*t[:,1];return out
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def normframe(p,a,b):
 r=frame(p[a,2]).T;v=(p[b,:2]-p[a,:2])@r
 M=r@np.diag(np.where(v>=0,1.,-1.))
 if abs(v[1])>abs(v[0]):M=M[:,[1,0]]
 return M
def geom(p,M,o):
 z=p.copy();z[:,:2]=(p[:,:2]-o)@M;u=np.stack([np.cos(p[:,2]),np.sin(p[:,2])],axis=1)@M;z[:,2]=fold(np.arctan2(u[:,1],u[:,0]));return z
def anchors(p):
 axis=abs(fold(p[:,2]))<np.deg2rad(2.);ob=abs(fold(p[:,2]))>np.deg2rad(40);tree=cKDTree(p[:,:2]);ret=[]
 for a in np.flatnonzero(axis):
  for b in sorted(tree.query_ball_point(p[a,:2],1.85)):
   if ob[b]:
    M=normframe(p,a,b);v=(p[b,:2]-p[a,:2])@M;ret.append((int(a),int(b),M,v))
 return ret
def neighbors(p):
 ii=cKDTree(p[:,:2]).query_pairs(1.48,output_type='ndarray');u,h=separating_axes(p,*ii.T);g=((p[ii[:,0],:2]-p[ii[:,1],:2])*u).sum(1)-h
 ne=[set() for _ in p]
 for (a,b),i in zip(ii,g):
  if i<=.035:ne[a].add(int(b));ne[b].add(int(a))
 return ne
def submotifs(p,ne,a,b):
 c=(p[a,:2]+p[b,:2])/2;u=p[b,:2]-p[a,:2];v=np.array([-u[1],u[0]])/np.linalg.norm(u)
 starts=sorted((ne[a]|ne[b])-{a,b},key=lambda i:(np.linalg.norm(p[i,:2]-c),i))[:5]
 got=set()
 for r in starts:
  sg=1 if (p[r,:2]-c)@v>0 else -1
  for balance in [-.45,.45]:
   use={r};nq=ne[r]-{a,b,r}
   while nq and len(use)<7:
    j=min(nq,key=lambda j:(np.linalg.norm(p[j,:2]-c)+balance*sg*((p[j,:2]-c)@v),j));use.add(j);nq=(nq|ne[j])-{a,b}-use
    if len(use) in [3,5,7] and use&ne[a] and use&ne[b]:got.add(tuple(sorted(use)))
 return sorted(got)
def xmax_overlap(p,q,eps=3e-9):
 # Collision mask for full squares; near-zero seams are guarded in final serialization.
 d=p[:,None,:2]-q[None,:,:2];a,b=p[:,2,None],q[None,:,2];ra=.5+.5*(abs(np.cos(a-b))+abs(np.sin(a-b)))
 v=np.maximum.reduce([abs(d[:,:,0]*np.cos(t)+d[:,:,1]*np.sin(t)) for t in (a,a+np.pi/2,b,b+np.pi/2)])
 return ((ra-v)>eps)
def hullconf(poly,p):
 d=p[:,:2];v=np.roll(poly,-1,axis=0)-poly;u=np.c_[v[:,1],-v[:,0]]/np.linalg.norm(v,axis=1)[:,None];ta=np.arctan2(u[:,1],u[:,0]);rad=half(p[:,2,None]-ta);pr=poly@u.T;pc=d@u.T
 overlap=((pc+rad>pr.min(0)+3e-9)&(pc-rad<pr.max(0)-3e-9)).all(1)
 for z in [p[:,2],p[:,2]+np.pi/2]:
  u=np.c_[np.cos(z),np.sin(z)];pp=poly@u.T;cc=(d*u).sum(1);overlap&=(cc+.5>pp.min(0)+3e-9)&(cc-.5<pp.max(0)-3e-9)
 return overlap
def guard(q):
 q=align(q);q[:,:2]*=1+3e-8;bb=serialize(q);v=verify(bb,len(q));return (max(DD(t['side']) for t in v.values()) if all(t['reason']=='ok' for t in v.values()) else None),bb,v
def register(src,out):
 out.mkdir(parents=True,exist_ok=True);dd=read(src,range(76,199));host=align(dd[104]);Ls=length(host);inc=DD(verify(group(src,105),105)['decimal']['side']);levels=[Ls+1e-6,(float(inc)+Ls)/2,float(inc)-.0001]
 A=anchors(host);V=np.array([z[3] for z in A]);tree=cKDTree(V);reg={};count=0;allpairs=0;donors=0;rawmotifs=0;tested_template=0
 for n,p in sorted(dd.items()):
  if n in [104,105,91,102,111,115,132,138,155,163,190]:continue
  p=align(p);ne=neighbors(p);ar=anchors(p);allpairs+=len(ar);donors+=1
  for a,b,M,v in ar:
   hit=tree.query_ball_point(v,.085)
   if not hit:continue
   local=geom(p,M,p[a,:2]);eo=abs(fold(local[b,2]-np.pi/4))
   if eo>np.deg2rad(2.5):continue
   for inds in submotifs(p,ne,a,b):
    pat=local[list(inds)];t1=abs(pat[:,2]);# Require mixed bearing and an exposed concave region, otherwise this is ordinary rectangle stitching.
    if not(np.any(t1<.10) and np.any(t1>.45)):continue
    polys=verts(pat).reshape(-1,2);hull=ConvexHull(polys);area=float(hull.volume-len(pat))
    if area<.12:continue
    rawmotifs+=1
    # Bucketing is only prescreen; accepted grafts always use unrounded source poses.
    desc=tuple(sorted(map(tuple,np.round(pat/[.025,.025,.025]).astype(int))))+(tuple(np.round(v/.025).astype(int)),)
    if desc in reg:continue
    reg[desc]=(n,a,b,inds,pat,v,area,hit)
 # Cap after deterministic stratification by source and motif size, not count outcomes. Context count is always two.
 by={}
 for key,r in reg.items():by.setdefault((r[0],len(r[3])),[]).append((key,r))
 retained=[]
 for key,vals in sorted(by.items()):
  vals.sort(key=lambda t:hashlib.sha256(repr(t[0]).encode()).hexdigest());retained.extend(v for _,v in vals[:15])
 cmap={};best=[[None]*3 for _ in range(2)];overall=[[None]*3 for _ in range(2)];stats=dict();div=0;tested=0;concave_adv=0;anchor_blocked=[0,0];h=half(host[:,2,None]);lo=host[:,:2]-h;hi=host[:,:2]+h;replaced=0;nontriv=0;wbest=None
 def candidate(save,key,ncount,L,q,tag):
  r=save[key]
  if r is None or ncount>r[0] or ncount==r[0] and L<r[1]-1e-8:
   s,bb,ck=guard(q)
   if s is not None and s<=DD(str(levels[key])):save[key]=(ncount,float(s),bb,ck,tag)
 for n,a,b,inds,pat,v,area,hit in retained:
  for ha in hit:
   aa,ab,M,w=A[ha];q=geom(pat,M.T,np.zeros(2));q[:,:2]+=host[aa,:2]
   # Joint two-landmark registration: share the vector mismatch between the landmarks, maintaining the established bearing frame.
   q[:,:2]+=(w-v)@M.T/2;vs=verts(q).reshape(-1,2);poly=vs[ConvexHull(vs).vertices];xr=np.where(np.all(hi>=vs.min(0)-1e-8,axis=1)&np.all(lo<=vs.max(0)+1e-8,axis=1))[0];mask=xmax_overlap(q,host[xr]);un=xr[mask.any(0)];cu=xr[hullconf(poly,host[xr])];tested+=1;assert set(un)<=set(cu)
   # Remove only colliding interior tiles. Both original (unmodified) input anchors are protected. A descriptor with lost anchors is a mismatched seam.
   valid=[aa not in cu and ab not in cu,aa not in un and ab not in un];anchor_blocked[0]+=int(not valid[0]);anchor_blocked[1]+=int(not valid[1]);concave_adv+=int(valid[1] and (not valid[0] or len(cu)>len(un)))
   key=(n,len(inds));stats.setdefault(key,[0,0,0]);stats[key][0]+=1
   # Identical local replay is a calibration only, not a foreign geometry success.
   same=[]
   for ti,di in enumerate(q):
    d=np.linalg.norm(host[:,:2]-di[:2],axis=1);j=np.argmin(d);same.append(bool(d[j]<1e-5 and abs(fold(host[j,2]-di[2]))<1e-5))
   alt=not all(same);nontriv+=int(alt and valid[1])
   for m,drop in enumerate([cu,un]):
    if not valid[m]:continue
    g=np.delete(host,drop,axis=0);full=np.r_[g,q];nc=len(full);L=length(full);stats[key][m+1]=max(stats[key][m+1],nc)
    meta=dict(donor=n,donor_anchors=[a,b],donor_indices=list(inds),host_anchors=[aa,ab],removed_ids=drop.tolist(),motif_size=len(q),hull_minus_material=area,anchor_mismatch=float(np.linalg.norm(w-v)),nonidentity=alt,identical_tiles=sum(same))
    for ix,lev in enumerate(levels):
     if L<lev+1e-9:
      candidate(overall[m],ix,nc,L,full,meta)
      if alt:candidate(best[m],ix,nc,L,full,meta)
    if alt and valid[0] and len(cu)>len(un) and L<levels[2]-1e-6 and m==1 and (wbest is None or len(cu)-len(un)>wbest[0]):
     s,bb,ck=guard(full)
     if s is not None:wbest=(len(cu)-len(un),str(s),bb,ck,meta)
 def dump(mat,prefix):
  R=[]
  for m in [0,1]:
   R.append([])
   for ix,z in enumerate(mat[m]):
    if z is None:R[m].append(None);continue
    cnt,L,bb,ck,mt=z;dest=f'{prefix}_{m}_{ix}.csv';(out/dest).write_bytes(bb);R[m].append(dict(n=cnt,side=L,v20=ck,details=mt,file=dest,sha=hashlib.sha256(bb).hexdigest()))
  return R
 results=dict(target=105,inc=str(inc),host=104,host_side=Ls,levels=levels,foreign_donors=donors,foreign_anchor_pairs=allpairs,host_anchor_pairs=len(A),raw_matching_motifs=rawmotifs,dedup_templates=len(reg),balanced_templates=len(retained),registered_cases=tested,anchor_blocked_hull_union=anchor_blocked,nonidentity_union_valid=nontriv,union_capacity_or_anchor_advantage=concave_adv,any_witness=dump(overall,'all'),nonidentity=dump(best,'nonid'))
 if wbest:
  v,s,bb,ck,mt=wbest;(out/'interdigitation.csv').write_bytes(bb);results['interdigitation']=dict(hull_extra_removed=v,side=s,v20=ck,details=mt,sha=hashlib.sha256(bb).hexdigest())
 (out/'results.json').write_text(json.dumps(results,indent=2));(out/'donor_cases.json').write_text(json.dumps([list(k)+v for k,v in sorted(stats.items())]));print('DONE',[(k,v) for k,v in results.items() if not isinstance(v,(list,dict))], [[None if x is None else (x['n'],x['side']) for x in row] for row in results['nonidentity']],flush=True)
if __name__=='__main__':register(*map(Path,sys.argv[1:3]))
