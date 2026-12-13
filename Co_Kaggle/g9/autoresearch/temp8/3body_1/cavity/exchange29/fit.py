"""Both search arms can read only the common search start and graph.json/specs.json."""
from pathlib import Path
import numpy as np,sys,json,ctypes as C,hashlib,time,gzip,itertools
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from diagnose import graphs,center
from transfer import read,length
from choose import align
from run29 import ev,ptr
from refit import refit,separating_axes
from transfer_patch import serialize,verify
from decimal import Decimal as DD
n=29
h=Path(__file__).parent
ip=C.POINTER(C.c_int);D=C.c_double;I=C.c_int
lib=C.CDLL(str(h/'edges.so'));lib.springs.argtypes=[I,ptr,D,I,ip,ptr,ptr,ptr];lib.springs.restype=D
lib.ineq.argtypes=[I,ptr,D,I,ip,ptr,ptr];lib.ineq.restype=None
PP=lambda a:a.ctypes.data_as(ptr)
PI=lambda a:a.ctypes.data_as(ip)
def sap(q,L,ij):
 a=np.zeros(len(ij));g=np.zeros((len(a),3*n+1));lib.ineq(n,PP(q),L,len(ij),PI(ij),PP(a),PP(g));return a,g
def solvefun(fun,x,k):
 return minimize(fun,x,jac=True,method='L-BFGS-B',options=dict(maxiter=k,maxfun=k,ftol=1e-18,gtol=4e-10,maxls=24,maxcor=14)).x
def optimize(q,L,ij,y,w,mode,k):
 ij=np.ascontiguousarray(ij,dtype=np.int32);y=np.array(y,dtype=float);w=np.array(w,dtype=float)
 def obj(x):
  p=x.reshape(-1,3);f,g,s=ev(p,L,mode);f+=lib.springs(n,PP(p),L,len(ij),PI(ij),PP(y),PP(w),PP(g));return f,g.ravel()
 return solvefun(obj,q.ravel().copy(),k).reshape(n,3)
ALL=np.ascontiguousarray(list(itertools.combinations(range(29),2))+[(i,j) for i in range(29) for j in range(29,33)],dtype=np.int32)
def spec(base,out):
 q=np.ascontiguousarray(center(read(base,[29])[29]));L=length(q);DDict=json.loads((out/'graph.json').read_text());A,B,T=([tuple(x) for x in DDict[k]] for k in ('add','drop','common'))
 v,_=sap(q,L,ALL);edges=[tuple(z) for z in ALL.tolist()];gap=dict(zip(edges,v));C=[tuple(x) for x in A+B+T]
 # Independent baseline can use the current graph and pose, never target or target incidences: alter contacts in a different random region, matching intended gap + edge type counts without knowledge of the target identity.
 pos=q[:,:2];rng=np.random.default_rng(413329);labs=[]
 for e in A+B:
  zz=[a for a in e if a<29];labs.append(zz)
 groups=[]
 for ec in A:
  core=set(i for i in ec if i<29);inc=lambda e:bool(core&set(e))
  groups.append(([e for e in A if inc(e)],[e for e in B if inc(e)]))
  close=lambda e:min(np.linalg.norm(pos[i]-pos[j]) for i in e if i<29 for j in core)<1.65
  groups.append(([e for e in A if close(e)],[e for e in B if close(e)]))
 groups.append((A,B))
 specs=[]
 for kk,(aa,bb) in enumerate(groups):
  for m in range(9):
   centerq=rng.uniform(-2.2,2.2,2)
   dd=[]
   for sub,isadd in [(aa,True),(bb,False)]:
    choices=[e for e in edges if (.015<gap[e]<1.05 if isadd else gap[e]<.015)]
    cur=[];used=set()
    for e in sub:
     same=[o for o in choices if o not in used and (o[1]>=n)==(e[1]>=n)]
     near=lambda k:np.linalg.norm(pos[k[0]]-centerq) if k[1]>=n else np.linalg.norm((pos[k[0]]+pos[k[1]])/2-centerq)
     pick=min(same,key=lambda k:4*abs(gap[e]-gap[k])+.38*near(k)+rng.uniform(0,.15))
     used.add(pick);cur.append(pick)
    dd.append(cur)
   specs.append([[aa,bb],dd])
 (out/'specs.json').write_text(json.dumps(specs));print(len(specs))
 # generic gradient check, strictly away from all nondifferentiable ties.
 rng=np.random.default_rng(9029);a=rng.normal(size=q.shape);a[:,2]*=.74;d=rng.normal(size=a.shape);gg,j=sap(a,6.1,ALL);eps=1e-6
 diff=(sap(a+eps*d,6.1,ALL)[0]-sap(a-eps*d,6.1,ALL)[0])/(2*eps)
 assert abs(diff-j[:,:-1]@d.ravel()).max()<1e-7
def run(base,out,m):
 src=read(base,[29])[29];q0=np.ascontiguousarray(center(src));baseG=graphs(align(src));targetD=json.loads((out/'graph.json').read_text());target={tuple(e) for k in ['common','add'] for e in targetD[k]}
 best=None;rows=[];specs=json.loads((out/'specs.json').read_text());t0=time.monotonic();pool=[]
 for it,s in enumerate(specs):
  aa,bb=s[m];k=it%9;q=q0.copy();cnt=np.zeros(n)
  for e in aa+bb:
   for i in e:
    if i<n:cnt[i]+=1
  theta=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4;idx=np.where((cnt>0)&(abs(theta)>.10))[0];idx=idx[np.argsort(-cnt[idx],kind='stable')]
  fidx=idx[k%len(idx)] if len(idx) else None
  if k%3 and fidx is not None:q[fidx,2]-=theta[fidx]*(2 if k%3==1 else 1.5)
  ij=aa+bb;opening=[.10,.18,.28][k//3]
  y=[0.]*len(aa)+[opening]*len(bb)
  w=[1.6]*len(aa)+[1.2]*len(bb)
  q=optimize(q,5.97+.026*(k//3),ij,y,w,1,280)
  q=optimize(q,5.939,ij,[0.]*len(aa)+[opening*.35]*len(bb),[.25]*len(aa)+[.12]*len(bb),0,330)
  q=optimize(q,5.9329,[],[],[],0,420)
  fits=[]
  for z in [q]:
   a=align(z);a[:,:2]+=1e-6;r=refit(a,7.,.55,clearance=1.2e-7)
   if r:fits.append(r)
  if fits:
   v,p=min(fits,key=lambda r:r[0]);gg=graphs(align(p));rr={'i':it,'v':v,'original_delta_edges':len(gg^baseG),'jaccard':len(gg&target)/len(gg|target),'target_add_found':sum(tuple(i) in gg for i in targetD['add']),'target_drop_gone':sum(tuple(i) not in gg for i in targetD['drop'])};pool.append((v,it,q.copy()))
   if best is None or v<float(best[0])+4e-7:
    byt=serialize(p);ck=verify(byt,n)
    if all(t['reason']=='ok' for t in ck.values()):
     side=max(DD(t['side']) for t in ck.values());rr['v20']=ck
     if best is None or side<best[0]:best=(side,it,ck,hashlib.sha256(byt).hexdigest());(out/f'best_{m}.csv').write_bytes(byt)
   rows.append(rr)
  else:rows.append({'i':it,'v':None})
  if it%20==0:print(it,m,best[:2] if best else None,round(time.monotonic()-t0,1),flush=True)
 # Same preregistered numeric nonlinear polish on best eight separated endpoints within each arm.
 selected=[]
 for vi,it,qi in sorted(pool,key=lambda a:a[0]):
  if len(selected)==8:break
  if any(np.linalg.norm(qi[:,0:2]-p[:,0:2],axis=1).max()<.008 for _,p in selected):continue
  selected.append((it,qi))
 for it,qi in selected:
  p=constrained(qi);a=align(p);a[:,:2]+=1e-6;r=refit(a,6.8,.4,clearance=2e-8)
  if not r:continue
  byt=serialize(r[1]);ck=verify(byt,n)
  if not all(t['reason']=='ok' for t in ck.values()):continue
  side=max(DD(t['side']) for t in ck.values());rows[it]['polished']=str(side);rows[it]['polished_v20']=ck
  if best is None or side<best[0]:
   best=side,it,ck,hashlib.sha256(byt).hexdigest();(out/f'best_{m}.csv').write_bytes(byt)
 rr=dict(best=[str(best[0]),*best[1:]],armspecs=len(specs),elapsed_s=time.monotonic()-t0);(out/f'arm_{m}.json').write_text(json.dumps(rr,indent=2));(out/f'rows_{m}.json.gz').write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0));print(rr,flush=True)
def constrained(q):
 # Use the actual SAT gap and dynamic wall envelope, no targeted graph and no frozen axes in either final polish.
 g0,_=sap(q,5.95,ALL);ij=np.ascontiguousarray(ALL[g0<.8]);x=np.r_[q.ravel(),5.98];f=np.zeros_like(x);f[-1]=1
 last=[None,None]
 def cb(z,part):
  if last[0] is None or not np.array_equal(last[0],z):last[:]=[z.copy(),sap(z[:-1],z[-1],ij)]
  return last[1][part]
 # Define center trust radius => pair SAT on excluded neighbors safe with final exact legality replay.
 bounds=[(z-.24,z+.24) if j%3!=2 else (z-.28,z+.28) for j,z in enumerate(x[:-1])]+[(5.90,6.12)]
 r=minimize(lambda x:(x[-1],f),x,jac=True,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=lambda x:cb(x,0)-2e-9,jac=lambda x:cb(x,1))],options=dict(maxiter=120,ftol=1e-12));return r.x[:-1].reshape(n,3)
if __name__=='__main__':
 path,out=map(Path,sys.argv[1:3])
 if sys.argv[3]=='prepare':spec(path,out)
 else:run(path,out,int(sys.argv[3]))
