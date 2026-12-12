from go import *
import ctypes as C,importlib.util
from scipy.optimize import minimize
def kern(out):
 l=C.CDLL(str((out/'kernel.so').resolve()));T=C.POINTER(C.c_double);l.loss.argtypes=[C.c_int,T,C.c_double,C.c_int,C.c_double,T,T];l.loss.restype=C.c_double;return l
def ev(p,L,md,z,lb):
 p=np.ascontiguousarray(p);gr=np.zeros_like(p);st=np.zeros(2);T=C.POINTER(C.c_double);f=lb.loss(len(p),p.ctypes.data_as(T),L,md,z,gr.ctypes.data_as(T),st.ctypes.data_as(T));return f,gr,st
def checkgrad(lb):
 r=np.random.default_rng(95456);out=[]
 for md in (0,1):
  errs=[]
  for t in range(7):
   z=r.uniform(-1.6,1.6,(7,3));d=r.normal(size=z.shape);v,g,_=ev(z,3.8,md,.024,lb);eps=2e-6;fd=(ev(z+d*eps,3.8,md,.024,lb)[0]-ev(z-d*eps,3.8,md,.024,lb)[0])/(2*eps);errs.append(float(abs(fd-(g*d).sum())))
  assert max(errs)<1e-5,errs;out.append(max(errs))
 return out
def hard(q,L,R=.41):
 q=q.copy();q[:,:2]-=.5*((q[:,:2]-half(q[:,2,None])).min(0)+(q[:,:2]+half(q[:,2,None])).max(0))
 n=len(q);K=2*n;i,j=cKDTree(q[:,:2]).query_pairs(1.415+2*np.sqrt(2)*R,output_type='ndarray').T;u,h,_,g=sep(q,i,j,0,0);k=len(i)
 rr=np.r_[np.arange(k).repeat(4),np.arange(k,k+2*K).repeat(2)];cc=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.tile(np.arange(K),2),np.full(2*K,K)].ravel()]
 vv=np.r_[np.c_[-u,u].ravel(),np.c_[np.repeat([-1.,1.],K),np.full(2*K,-.5)].ravel()];A=coo_matrix((vv,(rr,cc)),shape=(k+2*K,K+1)).tocsc();pos=q[:,:2].ravel()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=linprog(np.r_[np.zeros(K),1.],A_ub=A,b_ub=np.r_[-h-4e-9,-np.tile(np.repeat(half(q[:,2]),2),2)-4e-9],bounds=[*zip(pos-R,pos+R),(0,L)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 if not res.success:return None
 return res.fun,np.c_[res.x[:-1].reshape(-1,2),q[:,2]]
def real(src,out,md):
 lb=kern(out);errs=checkgrad(lb);p,S=source(src);L=S-.0002;old,weak=edges(p,0,0);arm=json.loads((out/f'arm_{md}.json').read_text());ids=sorted(set(json.loads((out/f'arm_{k}.json').read_text())['best'][1] for k in (0,1)));rr=[];best=None
 # Both raw arm winners crossed into both arms, fixed pre-existing poses only.
 for k in ids:
  bb=(out/f'full_{md}_{k}.csv').read_bytes();cks=verify(bb,len(p));score=max(DD(t['side']) for t in cks.values());ww=read(out/f'full_{md}_{k}.csv',[456])[456];base=arm['rows'][k];data=np.load(out/f'proxy_{md}_{k}.npz');q=data['restored'];z0=float(data['level']);apex=data['apex'];aa,aw=edges(apex,md,float(data['apexlevel']));born=aa-weak
  fixed=validate(q,L,0,0);rstage=[];held=ww.copy();keep=bb
  for x,stage in [(.5,270),(.12,330),(0.,540)]:
   def fun(w):
    f,g,st=ev(w.reshape(-1,3),L,md,z0*x,lb);return f,g.ravel()
   sol=minimize(fun,q.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':stage,'maxfun':stage,'maxls':24,'gtol':3e-10,'ftol':1e-16,'maxcor':12});q=sol.x.reshape(-1,3);v,g,st=ev(q,L,md,z0*x,lb);y=hard(q,S+.18,.41);r=dict(level=z0*x,nfev=sol.nfev,soft_penetrations=st.tolist(),loss=v)
   if y:
    b=serialize(y[1]);vz=verify(b,len(p));r['true_acceptance']={k:t['reason'] for k,t in vz.items()}
    if not all(t['reason']=='ok' for t in vz.values()):rstage.append(r);continue
    sc=max(DD(t['side']) for t in vz.values());r.update(true_checked_side=str(sc))
    if sc<score:score=sc;cks=vz;held=y[1].copy();keep=b
   rstage.append(r)
  h0,w0=edges(ww,0,0);h1,w1=edges(held,0,0)
  rr.append(dict(i=k,maximum_bevel_or_shrink=z0,remaining_at_fixed_pose_if_true=fixed,stages=rstage,raw_untrimmed_refit_side=base.get('legal_full_side'),best_true_square_side=str(score),v20=cks,apex_genuinely_new_contacts=len(born),raw_true_refit_still_near=len(born&h0),raw_true_refit_within_0p02=len(born&w0),best_true_still_near=len(born&h1),best_true_within_0p02=len(born&w1),sha=hashlib.sha256(keep).hexdigest()))
  (out/f'final_{md}_{k}.csv').write_bytes(keep)
  if best is None or score<best[0]:best=score,k
 (out/f'finish_{md}.json').write_text(json.dumps(dict(best=[str(best[0]),best[1]],rows=rr,gradient_maxerr=errs),indent=2));print(md,str(best[0]),flush=True)
def exactstats(src,out):
 z=json.loads((out/'plan.json').read_text());inc=DD(z['original']['decimal']['side']);p,S=source(src);old,weak=edges(p,0,0);rr=[];ar=[json.loads((out/f'arm_{k}.json').read_text()) for k in (0,1)]
 for md in (0,1):
  f=json.loads((out/f'finish_{md}.json').read_text())
  for r in f['rows']:
   path=out/f"final_{md}_{r['i']}.csv";raw=path.read_bytes();ck=verify(raw,456);assert ck==r['v20'];r['beats_exact_S13_on_all_parsers']=all(DD(v['side'])<inc for v in ck.values());r['delta_vs_exact_S13']=str(DD(ck['decimal']['side'])-inc)
  contacts=[]
  for r in ar[md]['rows']:
   if 'legal_full_side' not in r:continue
   ix=r['i'];q=read(out/f'full_{md}_{ix}.csv',[456])[456];cg,wg=edges(q,0,0);bb=set(map(tuple,r['new_pairs']));contacts.append(dict(i=ix,apex_new=len(bb),persist_to_zero_bevel_hard_refit=len(bb&cg),still_within_0p02=len(bb&wg)))
  rr.append(dict(md=md,final=f,contact_persistence_all_tapes=contacts))
 (out/'checks.json').write_text(json.dumps(dict(arms=rr),indent=2))
if __name__=='__main__':
 src,out=map(Path,sys.argv[1:3])
 if len(sys.argv)>3:real(src,out,int(sys.argv[3]))
 else:exactstats(src,out)
