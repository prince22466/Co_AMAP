from mesh import *
from pathlib import Path
import math,sys,json
from scipy.optimize import linprog
from scipy.sparse import hstack,vstack,csr_matrix,eye
def cold(n,L,seed):
 rng=np.random.default_rng(seed);v=rng.uniform(-1,1,(n*120,2));chosen=[int(rng.integers(len(v)))];d=np.ones(len(v))*999
 for _ in range(1,n):d=np.minimum(d,((v-v[chosen[-1]])**2).sum(1));chosen.append(int(np.argmax(d+rng.uniform(0,.028,len(d)))))
 a=rng.uniform(-.48,.48,n);x=v[chosen];i,j=np.triu_indices(n,1);u=np.exp(1j*a);delta=(x[j,0]-x[i,0])+1j*(x[j,1]-x[i,1]);di=u[i].conj()*delta;dj=u[j].conj()*delta;sep=np.maximum.reduce((abs(di.real),abs(di.imag),abs(dj.real),abs(dj.imag)));h=.5*(1+abs(np.cos(a[i]-a[j]))+abs(np.sin(a[i]-a[j])));x*=np.max((h+.035)/sep);extent=.5*(abs(u.real)+abs(u.imag));L0=2*np.max(abs(x)+extent[:,None])+.07;return np.c_[x,a],float(L0)
def jac(q,L,T):
 n=len(q);m=len(T);v=pts(q,L);z=v[T];A=det(v,T);J=np.zeros((m,3*n+1));rows=np.arange(m);rot=np.r_[np.zeros(4,complex),(1j*np.exp(1j*q[:,2,None])*corn).ravel()]
 for i in range(3):
  b=z[:,(i+1)%3];c=z[:,(i+2)%3];gx=b.imag-c.imag;gy=c.real-b.real;idx=T[:,i];m1=idx<4;w=np.where(m1)[0];J[w,-1]+=gx[w]*bound[idx[w]].real+gy[w]*bound[idx[w]].imag
  w=np.where(~m1)[0];base=3*((idx[w]-4)//4);J[w,base]+=gx[w];J[w,base+1]+=gy[w];J[w,base+2]+=gx[w]*rot[idx[w]].real+gy[w]*rot[idx[w]].imag
 return A,J
def solve(n,G,seed,remesh,steps=80):
 q,L=cold(n,G,seed);T=cdt(q,L);initial=L;trace=[];rng=np.random.default_rng(seed+994);old=T;changes=0;bad=0;actual=0;K=3*n+1;I=eye(K-1);Z=csr_matrix((K-1,1));L1=hstack([I,Z,-I]);L2=hstack([-I,Z,-I])
 for it in range(steps):
  if it%3==0:
   new=cdt(q,L)
   if remesh:
    changes+=int(not np.array_equal(T,new));T=new
  A,J=jac(q,L,T);floor=np.minimum(7e-7,.85*A);step=.26/(1+.012*it);trust=np.tile([step,step,.65*step],n);bounds=[*zip(-trust,trust),(-step,0),*[(0,None)]*(K-1)]
  # Identical linear program budget; small deterministic lateral compliance acts
  # only to choose among near-degenerate box-shortening moves.
  dw=rng.uniform(-.002,.002,K-1)
  obj=np.r_[dw,1.,np.full(K-1,.0015)]
  M=vstack([hstack([-csr_matrix(J),csr_matrix((len(A),K-1))]),L1,L2]);b=np.r_[A-floor,np.zeros(2*(K-1))];res=linprog(obj,A_ub=M,b_ub=b,bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9})
  if not res.success:bad+=1;continue
  z=res.x[:K];dq=z[:-1].reshape(n,3);dl=z[-1];alpha=1.
  for bt in range(22):
   nq=q+alpha*dq;nl=L+alpha*dl;a=det(pts(nq,nl),T)
   if min(a)>1e-9 and np.all(a>=.35*floor):break
   alpha*=.5
  else:bad+=1;continue
  L=nl;q=nq;actual+=1;trace.append([it,L,float(min(a)),bt,changes])
 # Guard v20 CSV against roundoff on sliver contacts: infinitesimal uniform
 # expansion of all centers, preserving unit sizes and all original separators.
 q[:,:2]*=1.0000008;h=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])));lo=np.min(q[:,:2]-h[:,None],axis=0);q[:,:2]-=lo;side=float(np.max(q[:,:2]+h[:,None]));return q,dict(seed=seed,n=n,arm='remesh'if remesh else'fixed',start_side=initial,side=side,paid_steps=steps,accepted_steps=actual,bad=bad,connectivity_changes=changes,trace=trace)
if __name__=='__main__':
 n=int(sys.argv[1]);L=float(sys.argv[2]);dd=Path(f'n{n}');dd.mkdir(exist_ok=True);data=[]
 for seed in range(4101,4113):
  for rem in [False,True]:
   q,r=solve(n,L,seed,rem);data.append(r);np.savetxt(dd/f"{r['arm']}_{seed}.csv",q,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
  print(n,seed,[(r['arm'],round(r['side'],6),r['connectivity_changes'])for r in data[-2:]],flush=True)
 (dd/'traces.json').write_text(json.dumps(data))
