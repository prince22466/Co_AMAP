from screen import *
from scipy.sparse import coo_matrix,eye,hstack,block_diag,vstack
from scipy.optimize import linprog,minimize
from scipy.spatial import cKDTree
from refit import separating_axes
from transfer_patch import serialize,verify,group
from decimal import Decimal as DD
import ctypes as C,warnings,hashlib
P=np.pi;PAD=1.5e-7
class Sym:
 def __init__(self,q,j,sym=True):
  self.j=j;self.n=n=len(q);r=[];c=[];data=[];K=0;self.base=np.zeros((n,3))
  for i,t in enumerate(j):
   if sym and i>t:continue
   if not sym:
    for s in (0,1,2):r.append(3*i+s);c.append(K+s);data.append(1.)
    K+=3
   elif i==t:
    for s in (0,1):r.append(3*i+s);c.append(K);data.append(1.)
    self.base[i,2]=round(q[i,2]/(P/4))*P/4;K+=1
   else:
    for s,tile,col,sgn in [(0,i,0,1),(1,i,1,1),(2,i,2,1),(0,t,1,1),(1,t,0,1),(2,t,2,-1)]:
     r.append(3*tile+s);c.append(K+col);data.append(sgn)
    K+=3
  self.M=coo_matrix((data,(r,c)),shape=(3*n,K)).tocsr();self.w=np.ravel(self.M.power(2).sum(0))
  ij=[3*i+s for i in range(n) for s in (0,1)];M=self.M[ij];self.C=M[:,np.asarray(M.power(2).sum(0)).ravel()>0]
 def rep(self,q):return self.M.T@(q-self.base).ravel()/self.w
 def exp(self,x):return (self.M@x).reshape(-1,3)+self.base
 def proj(self,q):return self.exp(self.rep(q))
def canon(q,j):
 q=q.copy()
 for i,k in enumerate(j):
  if i<k:q[k,2]=-q[i,2]+fold(q[k,2]+q[i,2])
 return q
def fixed(q,sym,R=.41):
 n=len(q);K=2*n;d=np.asarray(sym.C.shape[1]);i,j=cKDTree(q[:,:2]).query_pairs(1.42+2*2**.5*R,output_type='ndarray').T;u,h=separating_axes(q,i,j);k=len(i)
 rows=np.r_[np.arange(k).repeat(4),np.arange(k,k+2*K).repeat(2)];cols=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.tile(np.arange(K),2),np.full(2*K,K)].ravel()]
 vv=np.r_[np.c_[-u,u].ravel(),np.c_[np.repeat([-1.,1.],K),np.full(2*K,-.5)].ravel()];mat=coo_matrix((vv,(rows,cols)),shape=(k+2*K,K+1)).tocsr()
 B=block_diag((sym.C,np.ones((1,1)))).tocsr();p=q[:,:2].ravel();mean=sym.C.T@p/np.asarray(sym.C.sum(0)).ravel()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=linprog(np.r_[np.zeros(d),1.],A_ub=mat@B,b_ub=np.r_[-h-PAD,-np.tile(np.repeat(half(q[:,2]),2),2)-PAD],bounds=[*zip(mean-R,mean+R),(0,length(q)+3)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success:return None
 return np.c_[(sym.C@res.x[:-1]).reshape(-1,2),q[:,2]]
def kernel(out):
 l=C.CDLL(str((out/'kernel.so').resolve()));T=C.POINTER(C.c_double);l.loss.argtypes=[C.c_int,T,C.c_double,C.c_int,T,T];l.loss.restype=C.c_double;return l
def nonlinear(q,sym,H,nfev,mode,lb,bias=None):
 T=C.POINTER(C.c_double)
 def fun(x):
  p=np.ascontiguousarray(sym.exp(x));g=np.zeros_like(p);st=np.zeros(2);f=lb.loss(len(p),p.ctypes.data_as(T),H,mode,g.ctypes.data_as(T),st.ctypes.data_as(T))
  if bias is not None:
   # One weak anti-reflection force supplied identically to both arms. Bound
   # support on symmetry defect so it cannot make either objective unbounded.
   v=symmetry_delta(p,sym.j);d=v-bias;f+=.0025*np.sum(d*d);g+=.005*d
  return f,sym.M.T@g.ravel()
 r=minimize(fun,sym.rep(q),jac=True,method='L-BFGS-B',options={'maxiter':nfev,'maxfun':nfev,'gtol':3e-10,'ftol':1e-16,'maxls':24,'maxcor':12})
 return sym.exp(r.x),int(r.nfev)
def symmetry_delta(p,j):
 z=p[j][:,[1,0,2]].copy();z[:,2]=-z[:,2];v=(p-z)*.5;v[:,2]=fold(p[:,2]-z[:,2])/2;return v
def exact(q):
 b=serialize(q);v=verify(b,len(q));sc=max(DD(t['side']) for t in v.values()) if all(t['reason']=='ok' for t in v.values()) else None;return sc,b,v
def prepared(src):
 p0=ctr(read(src,[377])[377]);j,mis,ma,inv,selfn=match(p0,3);assert inv==0;p=canon(p0,j);s=Sym(p,j);q=s.proj(p);return p,j,s,q
