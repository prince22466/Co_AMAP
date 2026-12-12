"""One fixed-budget 274 trial per matched sector; exact checks only on actual full squares."""
from prepare import *
import ctypes as C,time,warnings
from scipy.optimize import minimize,linprog
from scipy.sparse import coo_matrix
from decimal import Decimal
P=C.c_void_p
K=BASE/'polygon.so';poly=C.CDLL(str(K.resolve())).loss;poly.argtypes=[C.c_int,P,C.c_double,C.c_int,P,P];poly.restype=C.c_double
K=BASE/'strict.so';satc=C.CDLL(str(K.resolve())).loss;satc.argtypes=[C.c_int,P,C.c_double,C.c_int,C.c_double,P,P];satc.restype=C.c_double
def ev(q,L,mode):
 q=np.ascontiguousarray(q.reshape(-1,3));g=np.zeros_like(q);stat=np.zeros(2)
 if mode=='poly':f=poly(len(q),q.ctypes.data,L,1,g.ctypes.data,stat.ctypes.data)
 else:f=satc(len(q),q.ctypes.data,L,0,0.,g.ctypes.data,stat.ctypes.data)
 return f,g.ravel(),stat
def axes(q,rad):
 i,j=cKDTree(q[:,:2]).query_pairs(rad,output_type='ndarray').T;a=q[i,2];b=q[j,2];t=np.c_[a,a+np.pi/2,b,b+np.pi/2];d=q[i,:2]-q[j,:2];h=.5+half(a-b);nx=np.cos(t);ny=np.sin(t);dot=d[:,:1]*nx+d[:,1:]*ny;face=np.abs(dot).argmax(1);k=np.arange(len(i));sign=np.where(dot[k,face]<0,-1.,1.);u=np.c_[sign*nx[k,face],sign*ny[k,face]];proj=(d*u).sum(1);T=(-d[:,0]*u[:,1]+d[:,1]*u[:,0]);return i,j,u,h,proj,face,T
def solveLP(obj,mat,b,bounds):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');return linprog(obj,A_ub=mat,b_ub=b,bounds=bounds,method='highs',options={'threads':1,'primal_feasibility_tolerance':2e-9,'dual_feasibility_tolerance':2e-9})
def fixed(q,posrad=.62):
 n=len(q);Z=2*n;gap=3e-7;i,j,u,h,pr,fa,tt=axes(q,1.416+2*np.sqrt(2)*posrad);k=len(i);ids=np.arange(Z)
 ix=np.r_[np.arange(k).repeat(4),np.arange(k,k+2*Z).repeat(2)];jx=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.tile(ids,2),np.full(2*Z,Z)].ravel()]
 vx=np.r_[np.c_[-u,u].ravel(),np.c_[np.repeat([-1.,1.],Z),np.full(2*Z,-.5)].ravel()];mat=coo_matrix((vx,(ix,jx)),shape=(k+2*Z,Z+1)).tocsc();p=q[:,:2].ravel();hh=np.repeat(half(q[:,2]),2);r=solveLP(np.r_[np.zeros(Z),1.],mat,np.r_[-h-gap,-np.tile(hh,2)-gap],[*zip(p-posrad,p+posrad),(0.,19.5)])
 if not r.success:return None
 w=np.c_[r.x[:-1].reshape(-1,2),q[:,2]];return float(r.x[-1]),w
def anglp(q,rad):
 # Signed current SAT face under true square support. At aligned material and
 # wall cusps use both extreme subgradients, not fictitious free corner width.
 n=len(q);Z=3*n;sr=.15;i,j,u,h,pr,fa,T=axes(q,1.42+2*np.sqrt(2)*sr);k=len(i);d=q[i,2]-q[j,2];c=np.cos(d);s=np.sin(d)
 hp=.5*(-np.sign(c)*s+np.sign(s)*c);cusp=np.minimum(abs(s),abs(c))<.008
 ii=np.r_[np.arange(k),np.flatnonzero(cusp)];hh=np.r_[hp,hp[cusp]]
 first=np.flatnonzero(cusp);hh[first]=.5;hh[k:]=-.5
 i=i[ii];j=j[ii];u=u[ii];h=h[ii];pr=pr[ii];oi=fa[ii]<2;T=T[ii];ai=T*oi-hh;aj=T*(~oi)+hh;k=len(i)
 rows=np.c_[3*i,3*i+1,3*i+2,3*j,3*j+1,3*j+2];vals=np.c_[-u,-ai,u,-aj];ix=[np.arange(k).repeat(6)];jx=[rows.ravel()];vx=[vals.ravel()];rhs=[pr-h-4e-7];p=np.arange(n);a=q[:,2];ca=np.cos(a);sa=np.sin(a);hc=half(a);h1=.5*(-np.sign(ca)*sa+np.sign(sa)*ca);wc=np.minimum(abs(ca),abs(sa))<.008
 for y in [0,1]:
  for sg in [-1,1]:
   jj=np.r_[p,p[wc]];dw=np.r_[h1,h1[wc]];dw[np.flatnonzero(wc)]=.5;dw[n:]=-.5;l=len(jj)
   ix.append(np.arange(k,k+l).repeat(3));jx.append(np.c_[3*jj+y,3*jj+2,np.full(l,Z)].ravel());vx.append(np.c_[np.full(l,sg),dw,np.full(l,-.5)].ravel());rhs.append(-hc[jj]-sg*q[jj,y]-4e-7);k+=l
 mat=coo_matrix((np.concatenate(vx),(np.concatenate(ix),np.concatenate(jx))),shape=(k,Z+1)).tocsc();bd=[(-sr,sr),(-sr,sr),(-rad,rad)]*n+[(15.5,19.5)];r=solveLP(np.r_[np.zeros(Z),1.],mat,np.concatenate(rhs),bd)
 if not r.success:return None
 return q+r.x[:-1].reshape(-1,3)
def pose_stats(raw,q):
 f0=sat(raw[:,None],raw[None,:]);f=sat(q[:,None],q[None,:]);mask=np.triu(np.ones(f.shape,bool),1);d=np.linalg.norm(q[:,:2]-raw[:,:2],axis=1);z=(q[:,2]-raw[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
 return dict(changed_contacts_at_0p01=int(((f0<.01)^(f<.01))[mask].sum()),donor_centers_ge_p1=int((d[:-1]>.1).sum()),donor_angles_ge_2deg=int((abs(z[:-1])>np.deg2rad(2)).sum()),entrant_displacement=float(d[-1]))
def serialize17(q):
 h=io.StringIO();ww=csv.writer(h,lineterminator='\n');ww.writerow(['id','n','square_id','x','y','angle']);n=len(q)
 for i,z in enumerate(q):ww.writerow([n*(n-1)//2+i,n,i,*[format(float(k),'.17g') for k in z]])
 return h.getvalue().encode()
def run(arm):
 z=np.load(BASE/'starts.npy');p=z[arm];plan=json.loads((BASE/'preflight.json').read_text());assert hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()==plan['start_array_sha256'];start=time.monotonic();rr=[];best=None
 for case,q0 in enumerate(p):
  cs=time.monotonic();q=q0.copy();row=dict(case=case,arm=arm,stages=[],correction_attempts=[]);top=None
  for L,num,mode in [(17.09,650,'poly'),(17.028,1000,'sat'),(16.987,1700,'poly'),(16.987,1400,'sat')]:
   def fun(x):
    f,g,st=ev(x,L,mode);return f,g
   r=minimize(fun,q.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxfun=num,maxls=22,maxcor=14,ftol=1e-16,gtol=7e-10));q=r.x.reshape(-1,3).copy();f,_,st=ev(q,L,mode);hard=fixed(q);rec=dict(L=L,mode=mode,nfev=r.nfev,soft_loss=float(f),max_penetration=float(st[0]),wall_violation=float(st[1]),hard_lp_side=None if hard is None else hard[0]);row['stages'].append(rec)
   if hard is not None and (top is None or hard[0]<top[0]):top=hard
  if top is not None:
   # Equal-cost deterministic trust-region attempts, centered on the current
   # hard-feasible incumbent. Only a fixed-angle exact affine witness can replace it.
   rad=.024
   for step in range(16):
    w=anglp(top[1],rad);hh=None if w is None else fixed(w,.46);status=None if hh is None else hh[0]
    if hh and hh[0]<top[0]-1.e-8:top=hh;rad=min(.04,rad*1.35)
    else:rad=max(.00020,rad*.53)
    row['correction_attempts'].append(status)
   # Strict all-parser evaluation on each case's final distinct physical LP candidate.
   v,w=top;bb=serialize17(w);ck=verify(bb,274);row['pinned_v20']=ck;row['sha256']=hashlib.sha256(bb).hexdigest();row.update(pose_stats(z[0,case],w));(BASE/('end_%s_%s.csv'%(arm,case))).write_bytes(bb);valid=all(a['reason']=='ok' for a in ck.values())
   if valid:
    width=max(Decimal(a['side']) for a in ck.values());row['strict_gate']=width<=Decimal('16.990');row['beats_s13_per_size']=width<Decimal('17'); 
    if best is None or width<best[0]:best=(width,case,row['sha256'])
  row.update(seconds=time.monotonic()-cs);rr.append(row);o=dict(arm=arm,done=len(rr),best=None if best is None else [str(best[0]),best[1],best[2]],secs=time.monotonic()-start,rows=rr);js(BASE/f'arm_{arm}.json',o);print(arm,case,row.get('pinned_v20',{}).get('decimal'),row['stages'][-1],round(row['seconds'],2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
