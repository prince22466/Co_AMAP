from pre import *
import ctypes as C,time
from scipy.optimize import minimize
from refit import refit
from transfer_patch import serialize,verify
from decimal import Decimal as DD
n=371;I=C.c_int;P=C.POINTER(C.c_double);PI=C.POINTER(C.c_int);D=C.c_double;lib=C.CDLL(str(H/'motion.so'));lib.motion.argtypes=[I,P,PI,I,D,D,P,P];lib.motion.restype=D
ptr=lambda a:a.ctypes.data_as(P)
ip=lambda a:a.ctypes.data_as(PI)
def calc(q,ed,f):
 g=np.zeros_like(q);ss=np.zeros(2);l=lib.motion(n,ptr(q),ip(ed),len(ed),T,f,ptr(g),ptr(ss));return l,g,ss
def phase(q,q0,edges,f,num,which):
 cur=q.copy();ix=np.flatnonzero(np.repeat(which,3));base=q0.ravel()[ix];dim=ix%3;delta=np.where(dim==2,.85,.8)
 def obj(x):
  cur.ravel()[ix]=x;v,g,ss=calc(cur,edges,f);return v,g.ravel()[ix]
 r=minimize(obj,cur.ravel()[ix],method='L-BFGS-B',jac=True,bounds=list(zip(base-delta,base+delta)),options=dict(maxiter=num,maxfun=num,ftol=1e-18,gtol=4e-9,maxls=22,maxcor=14));obj(r.x);v,g,ss=calc(cur,edges,f);return cur,dict(proxy=f,evals=r.nfev,loss=v,pair_max_depth=ss[0],wall_max_depth=ss[1])
def project(q):
 z=align(q);z[:,:2]+=1e-5;out=refit(z,22.,1.35,clearance=1.5e-7)
 if out is None:return None,None,None
 v,p=out;p[:,:2]*=1+3e-8;bb=serialize(p);ck=verify(bb,371)
 if not all(t['reason']=='ok' for t in ck.values()):return None,None,ck
 return p,bb,ck
def attempt(src,out,m):
 R=json.loads((out/'preflight.json').read_text());lst=[]
 for x in R:
  mm=x['witness'];p=placed(src/f'witness_{mm}.csv');v=np.array([[*t['xy'],t['bearing']] for t in x['pair']]);start=np.r_[p,v];start[:,:2]-=T/2
  # Use disjoint original territories only for the independent arm; the global arm and common polish move every tile.
  z=start.copy();d=np.linalg.norm(z[:369,None,:2]-z[None,369:,:2],axis=2);marks=np.r_[np.argmin(d,axis=1),[0,1]];ramp=np.zeros_like(z[:369,:2])
  for j in [0,1]:
   dxy=z[:369,:2]-z[369+j,:2];dd=np.linalg.norm(dxy,axis=1);ramp+=(.45*np.exp(-dd**2/9)/(dd+.06))[:,None]*dxy
  z[:369,:2]+=ramp
  edges=cKDTree(start[:,:2]).query_pairs(4.,output_type='ndarray')
  # A pair may approach by up to 2*.8*sqrt(2): 4.0 > sqrt(2)+2*.8*sqrt(2).
  edges=np.ascontiguousarray(np.r_[edges,np.c_[np.repeat(np.arange(n),4),np.tile(np.arange(n,n+4),n)]],dtype=np.int32);edges=edges[np.lexsort((edges[:,1],edges[:,0]))].copy()
  allm=np.ones(n,bool);rows=[]
  if m: # joint: same proxy gradient evaluation caps as sum over independent programs
   for f,k in [(0.,350),(.45,420),(.82,430)]:
    z,r=phase(z,start,edges,f,k,allm);rows.append(r)
  else:
   globalz=z.copy()
   for g in [0,1]:
    own=(marks==g);omit=369+(1-g);ed=edges[(edges[:,0]!=omit)&(edges[:,1]!=omit)].copy()
    # Each independently fitted territory sees the unmodified, frozen opposite donors.
    half0=start.copy();half0[own]=z[own]
    for f,k in [(0.,175),(.45,210),(.82,215)]:
     half0,r=phase(half0,start,ed,f,k,own);r['territory']=g;rows.append(r)
    globalz[own]=half0[own]
   z=globalz
  rows_pre=chain(z)
  # identical full-count square geometry and unrestricted territory assignments (same .8 displacement bound) after merge.
  opts=[]
  for f,k in [(1.,1100),(1.,700)]:
   z,r=phase(z,start,edges,f,k,allm);rows.append(r);u,bb,ck=project(z)
   if bb is not None:opts.append((max(DD(t['side']) for t in ck.values()),u,bb,ck))
  if not opts:
   # Deterministic all-pair separation fallback: radial center dilation, NOT a score win unless validated.
   zt=z.copy();lo=1.;hi=1.7
   for _ in range(42):
    mid=(lo+hi)/2;zt[:,:2]=z[:,:2]*mid;ss=calc(zt,edges[edges[:,1]<n],1.)[2]
    if ss[0]>0:lo=mid
    else:hi=mid
   zt[:,:2]=z[:,:2]*(hi+2e-7);bb=serialize(align(zt));ck=verify(bb,371)
   if all(t['reason']=='ok' for t in ck.values()):opts.append((max(DD(t['side']) for t in ck.values()),align(zt),bb,ck))
  rec=dict(source=mm,mode=['independent','joint'][m],first_chain=chain(start),proxy_chain=rows_pre,last_target_chain=chain(z),both_chosen_defects_distance=float(np.linalg.norm(v[0,:2]-v[1,:2])),stages=rows,last_full_target_max_moved=float(np.linalg.norm((z-start)[:369,:2],axis=1).max()),input_per_coord_bound=.8)
  if opts:
   s,u,bb,ck=min(opts,key=lambda x:x[0]);fout=out/f'witness_{mm}_{m}.csv';fout.write_bytes(bb);rec.update(legal_side=str(s),v20=ck,sha=hashlib.sha256(bb).hexdigest(),output=fout.name,strict_hit=s<DD(str(T)))
  lst.append(rec);print(mm,m,rec.get('legal_side'),rows[-1],flush=True)
 (out/f'arm_{m}.json').write_text(json.dumps(lst,indent=2))
if __name__=='__main__':attempt(*map(Path,sys.argv[1:3]),int(sys.argv[3]))
