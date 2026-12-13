from seeds55 import *
import ctypes as C,time,gzip,io,csv
from scipy.optimize import minimize
from refit import refit,separating_axes
from transfer_patch import serialize,verify
from run29 import ev,ptr
from decimal import Decimal as DD
n=55;GATE=DD('7.9511939068');hh=Path(__file__).parent
ip=C.POINTER(C.c_int);D=C.c_double;I=C.c_int
lib=C.CDLL(str(hh/'edges55.so'));lib.springs.argtypes=[I,ptr,D,I,ip,ptr,ptr,ptr];lib.springs.restype=D
lib.ineq.argtypes=[I,ptr,D,I,ip,ptr,ptr];lib.ineq.restype=None
PP=lambda a:a.ctypes.data_as(ptr)
PI=lambda a:a.ctypes.data_as(ip)
ALL=np.ascontiguousarray(list(itertools.combinations(range(n),2))+[(i,j) for i in range(n) for j in range(n,n+4)],dtype=np.int32)
def sap(q,L,ij):
 a=np.zeros(len(ij));g=np.zeros((len(a),3*n+1));lib.ineq(n,PP(q),L,len(ij),PI(ij),PP(a),PP(g));return a,g
def contact_select(q,it):
 L=7.95;v,_=sap(q,L,ALL);e=ALL[:n*(n-1)//2];v=v[:len(e)]
 center=q[54,:2] if it%2==0 else .5*(q[e[np.argmin(v),0],:2]+q[e[np.argmin(v),1],:2]);xy=(q[e[:,0],:2]+q[e[:,1],:2])/2
 R=np.linalg.norm(xy-center,axis=1);rng=np.random.default_rng(5500+it);ds=R+rng.uniform(-.3,.3,len(R));t=np.where(abs(v)<.055)[0];b=np.where((v>.055)&(v<.65))[0]
 drop=t[np.argsort(ds[t])[:4]];add=b[np.argsort(ds[b]+2.4*v[b])[:4]];ij=np.ascontiguousarray(np.r_[e[add],e[drop]],dtype=np.int32);return ij,len(add),len(drop)
def opt(q,L,ij,y,w,mode,k):
 ij=np.ascontiguousarray(ij,dtype=np.int32);y=np.array(y,dtype=float);w=np.array(w,dtype=float)
 def obj(x):
  p=x.reshape(-1,3);f,g,s=ev(p,L,mode);f+=lib.springs(n,PP(p),L,len(ij),PI(ij),PP(y),PP(w),PP(g));return f,g.ravel()
 r=minimize(obj,q.ravel().copy(),jac=True,method='L-BFGS-B',options=dict(maxiter=k,maxfun=k,ftol=1e-17,gtol=4e-10,maxls=22,maxcor=14));return r.x.reshape(n,3),r.nfev
def constrained(q):
 g0,_=sap(q,7.96,ALL);ij=np.ascontiguousarray(ALL[g0<.8]);x=np.r_[q.ravel(),8.06];f=np.zeros_like(x);f[-1]=1;last=[None,None]
 def cb(z,part):
  if last[0] is None or not np.array_equal(last[0],z):last[:]=[z.copy(),sap(z[:-1],z[-1],ij)]
  return last[1][part]
 bounds=[(z-.29,z+.29) if j%3!=2 else (z-.34,z+.34) for j,z in enumerate(x[:-1])]+[(7.8,8.5)]
 r=minimize(lambda x:(x[-1],f),x,jac=True,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=lambda x:cb(x,0)-2e-8,jac=lambda x:cb(x,1))],options=dict(maxiter=140,ftol=1e-12));return r.x[:-1].reshape(n,3)
def hard(q):
 p=align(q);p[:,:2]+=1e-6;return refit(p,8.9,.55,clearance=1.5e-7)
def validate(p):
 z=p.copy();z[:,:2]*=1+2e-8;bb=serialize(z);ck=verify(bb,55)
 if not all(t['reason']=='ok' for t in ck.values()):return None
 return max(DD(t['side']) for t in ck.values()),bb,ck
def run(out,m):
 t0=time.monotonic();q0=np.load(out/'starts.npy');assert hashlib.sha256(q0.astype('<f8').tobytes()).hexdigest()==json.loads((out/'seeds.json').read_text())['input_hash'];rows=[];pool=[];best=None
 for it,p in enumerate(q0):
  ij,na,nd=contact_select(p,it);q=p.copy();evi=[];opening=[.085,.15,.23][it%3]
  for L,num,mode,fr in [(8.015,270,1,1.),(7.941,260,0,.3),(7.944,380,0,0.)]:
   y=[0.]*na+[opening*fr]*nd;w=([1.7*fr]*na+[1.1*fr]*nd) if m else [0.]*(na+nd)
   q,ne=opt(q,L,ij,y,w,mode,num);evi.append(ne)
  fit=hard(q);rec=dict(i=it,v=None,evals=evi,add_count=na,drop_count=nd)
  if fit:
   v,p=fit;pool.append((v,it,q.copy()));rec['v']=v
   if best is None or v<float(best[0])+4e-7:
    ck=validate(p)
    if ck:
     side,bb,check=ck;rec['v20']=check
     if best is None or side<best[0]:best=side,it,check,hashlib.sha256(bb).hexdigest();(out/f'best_{m}.csv').write_bytes(bb)
  rows.append(rec)
  if it%32==0:print(m,it,None if best is None else float(best[0]),round(time.monotonic()-t0,1),flush=True)
 sel=[]
 for v,it,q in sorted(pool,key=lambda a:a[0]):
  if len(sel)==12:break
  if any(np.linalg.norm(q[:,:2]-z[:,:2],axis=1).max()<.025 for _,z in sel):continue
  sel.append((it,q))
 for it,q in sel:
  z=constrained(q);r=hard(z)
  if r is None:continue
  ck=validate(r[1])
  if ck is None:continue
  side,bb,check=ck;rows[it]['polished']=str(side);rows[it]['polished_v20']=check
  if best is None or side<best[0]:best=side,it,check,hashlib.sha256(bb).hexdigest();(out/f'best_{m}.csv').write_bytes(bb)
 rr=dict(best=[str(best[0]),*best[1:]],armspecs=len(q0),polishes=len(sel),elapsed_s=time.monotonic()-t0,gate_pass=best[0]<=GATE);(out/f'rows_{m}.json.gz').write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0));(out/f'arm_{m}.json').write_text(json.dumps(rr,indent=2));print(rr,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
