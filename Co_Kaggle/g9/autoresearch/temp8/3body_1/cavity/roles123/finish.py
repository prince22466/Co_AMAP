from go import *
from scipy.optimize import minimize,linear_sum_assignment
from scipy.spatial.distance import cdist
from refit import refit
import ctypes as C
def main(src,out):
 z=json.loads((out/'plan.json').read_text());q0=np.array([[.51,.51,0.],[1.8101,1.8101,np.pi/4],[.52,1.65,0.]])
 p=align(q0);r0=serialize(q0);v0=verify(r0,3);v=[]
 for name,ids in [('locked',[1,1]),('assigned',[2,0])]:
  q,r=patch(p,ids,[2,3],0,transfer=False,full=True);bb,ck=v20(q);(out/f'fixture_{name}.csv').write_bytes(bb);v.append([name,r,ck])
 assert v[1][1]['side']<2.277 and v[0][1]['side']>1+2**.5-1e-10
 rec=dict(input=v0,input_rigid_bound=rigid_lower(r0),fixture=v,analytic_locked_lower='1+sqrt(2): see README',followup=[])
 lib=C.CDLL(str((out/'kernel.so').resolve()));T=C.POINTER(C.c_double);lib.loss.argtypes=[C.c_int,T,C.c_double,C.c_int,T,T];lib.loss.restype=C.c_double
 def evq(p,L):
  p=np.ascontiguousarray(p);gr=np.zeros_like(p);st=np.zeros(2);f=lib.loss(len(p),p.ctypes.data_as(T),L,0,gr.ctypes.data_as(T),st.ctypes.data_as(T));return f,gr
 S=align(read(src,[123])[123]);vS=faces(S);vS-=vS.min(0);goal=z['strict']
 for k in [0,1]:
  a=json.loads((out/f'arm_{k}.json').read_text());rr=a['rows'][a['best'][1]];wa=rr['walls'];roles=rr['wall_ids'];q=align(read(out/f'best_{k}.csv',[123])[123]);L=length(q);q[:,:2]-=L/2;stages=[];best=L;b0=(out/f'best_{k}.csv').read_bytes();final=q.copy()
  for ix,(H,coef,nfun) in enumerate([(L-.045,.5,350),(goal,.13,650),(goal,0,650)]):
   def objective(x):
    pp=x.reshape(-1,3);y,g=evq(pp,H)
    for i,w in zip(roles,wa):
     j=w%2;sgn=1. if w>=2 else -1.;c,s=np.cos(pp[i,2]),np.sin(pp[i,2]);dh=.5*(np.sign(s)*c-np.sign(c)*s);e=sgn*pp[i,j]+half(pp[i,2])-H/2
     y+=coef*e*e;g[i,j]+=2*coef*e*sgn;g[i,2]+=2*coef*e*dh
    return y,g.ravel()
   sol=minimize(objective,q.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':nfun,'maxfun':nfun,'ftol':1e-16,'gtol':2e-9,'maxls':25});q=sol.x.reshape(-1,3);Q=align(q);rt=refit(Q,L+.45,.62,clearance=1.5e-7);t={'evaluations':sol.nfev,'target':H}
   if rt:
    l,qq=rt;cb,ck=v20(qq);t.update(side=length(qq),v20=ck)
    if t['side']<best:best=t['side'];b0=cb;final=qq.copy()
   stages.append(t)
  (out/f'polished_{k}.csv').write_bytes(b0);v=verify(b0,123);f=faces(final);f-=f.min(0);dd=cdist(S[:,:2]-S[:,:2].mean(0),final[:,:2]-final[:,:2].mean(0));u,t=linear_sum_assignment(dd)
  rec['followup'].append(dict(arm=k,stages=stages,best=best,strict_goal=goal,actual_vs_s13=best-float(z['incumbent']['decimal']['side']),final_role_gaps=[float(f[i,w]) for i,w in zip(roles,wa)],matched_center_rms=float(np.mean(dd[u,t]**2)**.5),matched_bearing_change_gt_2deg=int((abs((S[u,2]-final[t,2]+np.pi/4)%(np.pi/2)-np.pi/4)>np.deg2rad(2)).sum()),v20=v,sha256=hashlib.sha256(b0).hexdigest()))
 (out/'finish.json').write_text(json.dumps(rec,indent=2));print([(r['best'],r['final_role_gaps']) for r in rec['followup']])
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
