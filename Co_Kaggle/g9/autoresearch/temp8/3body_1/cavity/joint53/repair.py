"""One fixed-exterior all-angle ten-mover repair and one final all-center hard LP."""
from experiment import *
from scipy.optimize import minimize,linear_sum_assignment
import ctypes as C
from refit import refit
def mat(q):
 n=len(q);G=np.full((n,n),2.);np.fill_diagonal(G,-9.);e=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray')
 i,j=e.T;G[i,j]=G[j,i]=margin(q[i],q[j]);return G
def iclique(G,t):
 A=G>=-t;np.fill_diagonal(A,False);order=np.argsort(A.sum(1),kind='stable');A=A[np.ix_(order,order)]
 W=[int.from_bytes(b.tobytes(),'little') for b in np.packbits(A,axis=1,bitorder='little')]
 idx,upper,tim,nodes=component(W,1.3);return list(order[idx]),(len(idx),upper,tim,nodes)
def dist(p,old):
 A=cdist(p[:,:2],old[:,:2]);i,j=linear_sum_assignment(A);return dict(matched_rms=float(np.mean(A[i,j]**2)**.5),matched_over_01=int(sum(A[i,j]>.1)),matched_max=float(max(A[i,j])))
def run(src,out,tag):
 g=json.loads((out/'selection.json').read_text());ids=g[tag]['ids'];p=align(read(src,[52])[52]);p[:,:2]=p[:,:2]*(1+5e-8)+.0001;ext=stationary(ids,p);old=p[ids]
 pieces=[old]
 for a in [0,45,15,75,30,60,22.5,67.5]:
  vv,b=bank(ext,L,a);pieces+=[far(vv,16)]+b[:2]
 q=uniq(np.vstack([v for v in pieces if len(v)]));G=mat(q);hist=[];lo,hi=-1e-8,.4;sol=None
 def trial(t):
  idx,status=iclique(G,t);hist.append([float(t),list(status)]);return idx,status
 idx,st=trial(7e-10)
 if len(idx)>=9:
  r=q[idx];r1=np.vstack((ext,r));r1[:,:2]*=1+3e-9;legal=v20(r1,out,tag+'_joint_legal.csv');legal['motion']=dist(r,old)
 else:legal=None
 idx,st=trial(hi)
 assert len(idx)>=10
 def choose(idx):
  from itertools import combinations
  # Only reduce if candidate clique is larger than target; deterministic elimination by worst summed overlap.
  idx=list(idx)
  while len(idx)>10:
   d=np.maximum(0,-G[np.ix_(idx,idx)]);np.fill_diagonal(d,0);idx.pop(int((d*d).sum(axis=0).argmax()))
  return idx
 sol=choose(idx)
 for _ in range(10):
  t=(lo+hi)/2;idx,st=trial(t)
  if len(idx)>=10:hi=t;sol=choose(idx)
  else:lo=t # in event of timeout this is only heuristic; see statuses
 start=q[sol].copy();w=np.vstack((ext,start));w[:,:2]-=L/2;M=len(ext);N=len(w);so=C.CDLL(str((out/'loss.so').resolve()));D=C.c_double;I=C.c_int;P=C.c_void_p
 fn=so.loss;fn.argtypes=[I,P,D,I,D,P,P];fn.restype=D
 def loss(x,detail=False):
  w[M:]=x.reshape(-1,3);grad=np.zeros_like(w);st=np.zeros(2);f=fn(N,w.ctypes.data,L,0,0.,grad.ctypes.data,st.ctypes.data)
  return [float(f),st.tolist()] if detail else(f,grad[M:].ravel().copy())
 x=w[M:].ravel().copy();initial=loss(x,True)
 rr=minimize(loss,x,method='L-BFGS-B',jac=True,options=dict(maxiter=1200,maxls=40,ftol=1e-15,gtol=1e-10,maxcor=14));final=loss(rr.x,True);w[:,:2]+=L/2
 soft=w.copy();np.savez_compressed(out/(tag+'_states.npz'),finite_pool=q,start=start,soft=soft)
 i,j=np.triu_indices(len(w),1);gap=margin(w[i],w[j]);o=int(gap.argmin());k=np.unravel_index((L/2-abs(w[:,:2]-L/2)-half(w[:,2,None])).argmin(),(N,2))
 # One hard global-center LP using the active SAT face after the nonlinear repair, not multiple starts.
 rt=refit(align(w),L+1.,1.5,clearance=1.5e-7)
 outv=None
 if rt is not None:outv=v20(rt[1],out,tag+'_hard53.csv')
 rec=dict(initial=initial,final=final,iterations=int(rr.nit),status=str(rr.message),candidate_sites=len(q),graph_tests=hist,least_sampled_max_penetration=hi,chosen_sites=list(map(int,sol)),seed_motion=dist(start,old),final_motion=dist(w[M:],old),worst_pair=[int(i[o]),int(j[o]),float(gap[o])],worst_wall=[int(k[0]),int(k[1])],exterior_count=M,joint_zero_overlap=legal,final53=outv)
 js(out/(tag+'_repair.json'),rec);print(tag,'joint',legal['n'] if legal else None,'finite penetration',hi,'soft',final,'true53',None if outv is None else outv['v20']['decimal']['side'],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
