import os,sys,ctypes as ct,math,json,hashlib,gzip
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree,ConvexHull
from transfer_patch import serialize,verify,group
from transfer import read,length
from choose import align
from cavity import half
from collections import Counter
PI=math.pi;D=PI/180
def st(x):return np.ascontiguousarray(x,dtype='float64')
def ptr(x):return x.ctypes.data_as(ct.c_void_p)
def scores(p,L,x):
 x=st(x);y=np.empty(len(x));lib.scores(ptr(p),len(p),float(L),ptr(x),len(x),ptr(y));return y
def optimize(p,L,x,r=.36):
 z=st(x).copy();v=lib.refine(ptr(p),len(p),float(L),ptr(z),r);return v,z
def origin(p,L):
 p=align(p);h=half(p[:,2,None]);span=(p[:,:2]+h).max(0);factor=(L-1e-4-max(span))/(max(span)-1)
 p[:,:2]*=1+.38*factor;p=align(p);p[:,:2]+=1e-5;return p
def bound(p,L):
 g=np.linspace(0,L,int(np.ceil(L/.025))+1);xx,yy=np.meshgrid(g,g);Q=np.c_[xx.ravel(),yy.ravel()];r=cKDTree(p[:,:2]).query(Q)[0]-.5
 f=np.minimum(np.minimum(Q,L-Q).min(1),r);u=2*(max(f)+L/(len(g)-1)/2**.5)+1e-7
 return float(u) # every unit square contains a disk r=.5; min of 1-Lipschitz functions is 1-Lipschitz
def roots(p,L,bear,lim):
 g=np.linspace(.15,L-.15,int(L/.09)+1);x,y=np.meshgrid(g,g);xy=np.c_[x.ravel(),y.ravel()];q=np.c_[np.repeat(xy,len(bear),axis=0),np.tile(bear,len(xy))];ss=scores(p,L,q);keep=[]
 for i in np.argsort(-ss,kind='stable'):
  if min([9.]+[np.linalg.norm(q[i,:2]-z[:2]) for v,z in keep])<.8:continue
  keep.append(optimize(p,L,q[i],.35))
  if len(keep)>=lim:break
 return sorted(keep,key=lambda v:-v[0])
def children(p,v,z,trail,L,ids,mins,bear,step):
 near=sorted((np.linalg.norm(z[:2]-p[k,:2]),k) for k in ids if k not in [x[0] for x in trail] and np.linalg.norm(z[:2]-p[k,:2])<1.6)[:5]
 out=[];cnt=Counter()
 for dist,k in near:
  cx,cy,b=p[k];u=np.arctan2(z[1]-cy,z[0]-cx)
  if len(trail) and np.linalg.norm(p[k,:2]-np.array(trail[-1][1][:2]))>2.42:continue
  # all bearings fixed in advance; direction must move toward the tracked vacancy.
  dirs=[u,u-.32,u+.32]+[j*PI/4 for j in range(8)]+[b+j*PI/2 for j in range(4)]
  dirs=list(dict.fromkeys(round((a+PI)%(2*PI)-PI,10) for a in dirs if np.cos(a-u)>.36))
  rots=[0.,-2*D,2*D,-7*D,7*D,-.15*D,.15*D]
  opts=[]
  for rot in rots:
   for a in dirs:
    cnt['attempted']+=1;m=lib.move(ptr(p),len(p),float(L),k,rot,a)
    if m<mins:continue
    # Stay a positive distance inside the first collision/wall.
    m=min(m-.0000006,dist*.88);dx=m*np.cos(a);dy=m*np.sin(a);new=[cx+dx,cy+dy,b+rot]
    if any(np.linalg.norm(np.array(new)-rr[2])<.003 for rr in opts):continue
    opts.append((m,a,new,rot))
  # Fixed per mover effort; retain both directional and angled variants under an equal cap.
  opts.sort(key=lambda t:-(t[0]*np.cos(t[1]-u)+.09*abs(t[3])))
  chosen=opts[:3]
  if len(opts)>3:
   alts=[r for r in opts[3:] if all(abs(r[3]-s[3])>.001 for s in chosen)]
   if alts:chosen+=alts[:1]
  for m,a,new,rot in chosen:
   q=p.copy();q[k]=new;cnt['legal_endpoints']+=1
   # Only score at the trailing edge of this move, or the middle of released
   # clearance and another neighboring void. No global jumping to an unrelated hole.
   head=np.array([np.cos(a),np.sin(a)]);tgn=np.array([-head[1],head[0]])
   pts=np.array([p[k,:2]-r*head+s*tgn for r in (.50,.76,1.) for s in (-.38,0.,.38)])
   bb=list(dict.fromkeys(round(t%(PI/2),8) for t in (0.,b,new[2],z[2],PI/4,*bear)))
   ys=st(np.c_[np.repeat(pts,len(bb),axis=0),np.tile(bb,len(pts))]);vals=scores(q,L,ys);ix=int(vals.argmax())
   val,zz=optimize(q,L,ys[ix],.34)
   d=[int(k),p[k].tolist(),q[k].tolist(),float(a),float(m),float(val),zz.tolist()]
   out.append((q,val,zz,trail+[d]))
 return out,cnt
def search(p,L,ids,bear,fixture=False):
 n=len(p);beg=roots(p,L,bear,8);base=beg[0][0];arms=[];rng=np.random.default_rng(20261211)
 for arm in (0,1):
  queue=[(p,sc,z,[]) for sc,z in beg];best=queue[0];deeps=[];stats=[]
  for depth in range(1,7):
   leaves=[];cnt=Counter()
   for q,v,z,tr in queue:
    ch,co=children(q,v,z,tr,L,ids,.006 if fixture else .0012,bear,depth);leaves+=ch;cnt.update(co)
   if not leaves:break
   for qq,vv,zz,tt in leaves:
    key=hashlib.sha256(serialize(qq)).hexdigest();record={'updates':[[k,new] for k,old,new,aa,mm,v,z in tt],'depth':depth,'arms':[arm]}
    if key not in visited:visited[key]=record
    elif arm not in visited[key]['arms']:visited[key]['arms'].append(arm)
   ix=np.argmax([t[1] for t in leaves]);local=leaves[ix]
   deeps.append([len(leaves),float(local[1]),len(local[-1])])
   if local[1]>best[1]:best=local
   cnt['endpoint_rotations']=sum(abs(t[-1][-1][1][2]-t[-1][-1][2][2])>.0001 for t in leaves);stats.append(dict(cnt))
   indices=np.argsort([-t[1] for t in leaves],kind='stable') if arm else rng.permutation(len(leaves))
   queue=[];used=set()
   for j in indices:
    q,v,z,tr=leaves[j];key=(tuple(sorted(x[0] for x in tr)),*np.round(z[:2]*8).astype(int))
    if key in used:continue
    used.add(key);queue.append(leaves[j])
    if len(queue)==8:break
   if not queue:break
  q,v,z,tr=best
  arms.append(dict(arm=['uninformed','tracked_margin'][arm],starts=len(beg),depth=deeps,stats=stats,best=float(v),final_pose=z.tolist(),trail=tr))
 return dict(unchanged_sampled=base,unchanged_disk_upper=bound(p,L),initial_voids=[[float(v),z.tolist()] for v,z in beg],arms=arms)
def vert(w):
 x,y,a=w;c=np.cos(a);s=np.sin(a);return np.array([x,y])+np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])@np.array([[c,s],[-s,c]])
def compsep(A,B):
 score=-1e30
 for z in [A,B]:
  d=np.roll(z,-1,axis=0)-z;u=np.stack([-d[:,1],d[:,0]],1)/np.linalg.norm(d,axis=1)[:,None];a=A@u.T;b=B@u.T
  score=max(score,(a.min(0)-b.max(0)).max(),(b.min(0)-a.max(0)).max())
 return float(score)
def maxhw(a,b):
 l,r=sorted([a,b]);return 2**-.5 if np.ceil((l-PI/4)/(PI/2))*PI/2+PI/4<=r else float(max(half(l),half(r)))
def audit(p,L,tr):
 R=[];p=p.copy()
 for k,a,b,ang,dist,val,z in tr:
  a=st(a);b=st(b);assert np.allclose(p[k],a,atol=2e-12,rtol=0);start=a.copy();start[2]=b[2];vv=np.r_[vert(start),vert(b)];sw=vv[ConvexHull(vv).vertices];wall=min(sw.min(),(L-sw).min());rg=min(*a[:2],*(L-a[:2]))-maxhw(a[2],b[2]);mg=wall;rm=rg
  for j,w in enumerate(p):
   if j==k:continue
   if min(np.linalg.norm(w[:2]-a[:2]),np.linalg.norm(w[:2]-b[:2]))>3.1:continue
   mg=min(mg,compsep(sw,vert(w)));delta=a[:2]-w[:2];s=-1e9
   for phi in [w[2],a[2],b[2],(a[2]+b[2])/2]:
    for t in (phi,phi+PI/2):s=max(s,abs(delta@np.array([np.cos(t),np.sin(t)]))-half(w[2]-t)-maxhw(a[2]-t,b[2]-t))
   rm=min(rm,s)
  assert mg>9e-8 and rm>9e-8,(mg,rm)
  p[k]=b;R.append(dict(min_translation_swept_polygon_clearance=mg,min_rotation_positive_axis_clearance=rm,v20=verify(serialize(p),len(p))))
  assert all(t['reason']=='ok' for t in R[-1]['v20'].values())
 return R,p
def save(p,L,r,tag,out):
 for j,arm in enumerate(r['arms']):
  audits,q=audit(p,L,arm['trail']);arm['intermediate_sweep_checks']=audits
  if arm['best']>1+5e-7:q=np.r_[q,[arm['final_pose']]]
  b=serialize(q);v=verify(b,len(q));assert all(t['reason']=='ok' for t in v.values());arm['count']=len(q);arm['v20']=v;name=f'{tag}_{j}.csv';(out/name).write_bytes(b);arm['file']=name;arm['sha256']=hashlib.sha256(b).hexdigest()
 return r
def main(src,out):
 global lib,visited
 visited={}
 lib=ct.CDLL(str((out/'moves.so').resolve()));d=ct.c_double;I=ct.c_int;P=ct.c_void_p
 for f,ts,res in [('move',[P,I,d,I,d,d],d),('scores',[P,I,d,P,I,P],None),('refine',[P,I,d,P,d],d)]:
  fn=getattr(lib,f);fn.argtypes=ts;fn.restype=res
 # Regular top/bottom fixed, oblique middle movers, distributed voids not a supplied grid solution.
 L=3.12;p=st([[x,y,0] for x in (.52,1.56,2.60) for y in (.502,2.618)]+[[.927,1.56,-3*D],[2.124,1.56,2*D]])
 # Center guards in top/bottom row; none overlap. Logical immutable labels for this mechanism control.
 plant=save(p,L,search(p,L,[6,7],[0.,PI/4,2*D,-3*D],True),'fixture',out)
 (out/'fixture.json').write_text(json.dumps(plant,indent=2));print('fixture',plant['unchanged_disk_upper'],[(a['count'],a['best']) for a in plant['arms']],flush=True)
 assert max(a['count'] for a in plant['arms'])==9
 visited={};srcd=read(src,[146,147]);L=length(srcd[147])-.0002;p=origin(srcd[146],L);bear=np.unique(np.round(p[:,2]%(PI/2),7)).tolist()+[PI/4];r=save(p,L,search(p,L,list(range(len(p))),bear),'real',out)
 (out/'placed146.csv').write_bytes(serialize(p));(out/'finite_paths.json.gz').write_bytes(gzip.compress(json.dumps(visited,separators=(',',':')).encode(),mtime=0))
 r.update(visited=len(visited),target=L,source=verify(group(src,146),146),incumbent=verify(group(src,147),147),registered_v20=verify(serialize(p),len(p)),source_sha=hashlib.sha256(src.read_bytes()).hexdigest());(out/'result.json').write_text(json.dumps(r,indent=2))
 print('n146',r['unchanged_sampled'],r['unchanged_disk_upper'],[(a['count'],a['best'],len(a['trail'])) for a in r['arms']],flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
