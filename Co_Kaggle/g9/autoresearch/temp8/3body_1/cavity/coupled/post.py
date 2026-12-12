from fit import *
import ctypes as C,hashlib
from scipy.optimize import minimize
def center(q):
 h=half(q[:,2,None]);r=q.copy();r[:,:2]-=.5*((r[:,:2]-h).min(0)+(r[:,:2]+h).max(0));return r
def hardfixed(q,L,tol=4e-9):
 n=len(q);K=2*n;q=center(q);i,j=cKDTree(q[:,:2]).query_pairs(2.85,output_type='ndarray').T;u,g=allsep(q,i,j);k=len(i);ids=g.argmax(1);u=u[np.arange(k),ids];h=((q[i,:2]-q[j,:2])*u).sum(1)-g[np.arange(k),ids];rr=np.r_[np.arange(k).repeat(4),np.arange(k,k+2*K).repeat(2)];cc=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.tile(np.arange(K),2),np.full(2*K,K)].ravel()]
 vv=np.r_[np.c_[-u,u].ravel(),np.c_[np.repeat([-1.,1.],K),np.full(2*K,-.5)].ravel()];mat=coo_matrix((vv,(rr,cc)),shape=(k+2*K,K+1)).tocsc();pos=q[:,:2].ravel()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=linprog(np.r_[np.zeros(K),1.],A_ub=mat,b_ub=np.r_[-h-tol,-np.tile(np.repeat(half(q[:,2]),2),2)-tol],bounds=[*zip(pos-.45,pos+.45),(0,L)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 if not res.success:return None
 w=np.c_[res.x[:-1].reshape(-1,2),q[:,2]];bb=serialize(w);ck=verify(bb,len(w))
 if not all(t['reason']=='ok' for t in ck.values()):return None
 return max(DD(v['side']) for v in ck.values()),w,bb,ck
def physics(p,q,z):
 ii,jj=np.triu_indices(len(q),1);m=np.linalg.norm(q[ii,:2]-q[jj,:2],axis=1)<1.50;io=ii[m];jo=jj[m];uq,gq=allsep(q,io,jo);ua,ga=allsep(p,io,jo);a=ga.max(1);b=gq.max(1);born=(a>.02)&(b<1e-5);pairs=[]
 for ids,v in zip(z['pair_ids'],z['source_faces']):
  o,k=ids;v=np.array(v);extra=np.arctan2(v[1],v[0])-p[o,2];th=extra+q[o,2];u=np.array([np.cos(th),np.sin(th)]);pred=(q[o,:2]-q[k,:2])@u-.5-half(q[k,2]-th);phys=allsep(q,np.array([o]),np.array([k]))[1].max()
  pairs.append(dict(ids=ids,original_owner_directed_face_gap=float(pred),actual_best_gap=float(phys),old_face_still_max=bool(phys-pred<1e-7),still_contact=bool(abs(phys)<1e-5)))
 return dict(target_pair_physics=pairs,new_contact_pairs=np.c_[io[born],jo[born]].tolist(),new_count=int(born.sum()),realized_angles_deg=np.rad2deg((q[z['ids'],2]-p[z['ids'],2]+P/4)%(P/2)-P/4).tolist(),mean_abs_bearing_change_deg=float(np.rad2deg(abs((q[:,2]-p[:,2]+P/4)%(P/2)-P/4).mean())))
def main(src,out,arm):
 p,r=load(src,out);inc=length(p);ar=json.loads((out/f'arm_{arm}.json').read_text());lib=C.CDLL(str((out/'kernel.so').resolve()));T=C.POINTER(C.c_double);lib.loss.argtypes=[C.c_int,T,C.c_double,C.c_int,C.c_double,T,T];lib.loss.restype=C.c_double;ans=[];best=None
 # Each of the four qualifying loaded combinations gets the same bounded fit in each arm.
 for z in ar['rows']:
  if not z.get('v20'):continue
  k=z['i'];q=read(out/f'hard_{arm}_{k}.csv',[len(p)])[len(p)];rawq=q.copy();b=(out/f'hard_{arm}_{k}.csv').read_bytes();ck=z['v20'];v0=max(DD(t['side']) for t in ck.values());top=(v0,q,b,ck);q=center(q);ids=np.array(z['ids']);target=p[ids,2]+z['steps'];rr=[]
  for t,(H,coef,count) in enumerate([(min(inc+.012,float(v0)-.003),.30,200),(inc-.0001,.05,480),(inc-.00035,0.,640)]):
   def f(x):
    w=np.ascontiguousarray(x.reshape(-1,3));grad=np.zeros_like(w);st=np.zeros(2);sc=lib.loss(len(w),w.ctypes.data_as(T),H,0,0.,grad.ctypes.data_as(T),st.ctypes.data_as(T));ang=(w[ids,2]-target+P/4)%(P/2)-P/4;sc+=coef*(ang@ang);grad[ids,2]+=2*coef*ang;return sc,grad.ravel()
   sol=minimize(f,q.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':count,'maxfun':count,'gtol':3e-10,'ftol':1e-16,'maxls':22,'maxcor':12});q=sol.x.reshape(-1,3);v=hardfixed(q,inc+.8);rr.append(dict(nfev=sol.nfev,hard_side=None if v is None else str(v[0])))
   if v is not None and v[0]<top[0]:top=v
  v,w,b,ck=top;(out/f'final_{arm}_{k}.csv').write_bytes(b);summ=dict(i=k,raw_physics=physics(p,rawq,z),final_physics=physics(p,w,z),stages=rr,final_side=str(v),v20=ck,sha=hashlib.sha256(b).hexdigest());ans.append(summ)
  if best is None or v<best[0]:best=v,k
  (out/f'finish_{arm}.json').write_text(json.dumps(dict(best=[str(best[0]),best[1]],rows=ans),indent=2))
if __name__=='__main__':main(*[Path(t) for t in sys.argv[1:3]],int(sys.argv[3]))
