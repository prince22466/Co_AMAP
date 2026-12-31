"""Building-wide heat-service optimizer for fixed per-AHU schedules. Exact
linear multi-room thermal coupling and group-level actuator capacities; no
simulation, identifiers, private signals or file loads inside solver.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,hstack,vstack,eye

def solve_global(Z,A,patterns,S,R,P,group,areas,outside,cur,we,fan,COP,AIR,dmins,caps,upper,lower,first_q=None,term=None,soft_hi=None,soft_weight=None,soft_sigma=None):
 H,n=Z.shape;G=len(areas);N=H*n;Zf=Z.ravel();A=csr_matrix(A);I=eye(N,format='csr');group=np.asarray(group,int);pat=patterns[:,group];sat=S[:,group];pk=P[:,group];amin=AIR*pk*dmins[group];amax=AIR*pk;ix=np.flatnonzero(pat.ravel());
 U=upper.ravel();L=lower.ravel();loair=amin.ravel();hiair=amax.ravel();sf=sat.ravel();mats=[A,-A,(I-csr_matrix(A.multiply(hiair[:,None])))[ix],(-I+csr_matrix(A.multiply(loair[:,None])))[ix]];vals=[U-Zf,Zf-L,(hiair*(Zf-sf))[ix],(-loair*(Zf-sf))[ix]]
 rows=[];cols=[];data=[];cb=[];i=0
 for t in range(H):
  for g in range(G):
   if not patterns[t,g]:continue
   js=np.flatnonzero(group==g);rows.extend([i]*len(js));cols.extend((t*n+js).tolist());data.extend((1./np.maximum(lower[t,js]-S[t,g],.2)).tolist());cb.append(caps[g]);i+=1
 if i:mats.append(csr_matrix((data,(rows,cols)),shape=(i,N)));vals.append(np.asarray(cb))
 if term is not None:mats.append(csr_matrix(term[0]));vals.append(term[1])
 M=vstack(mats,format='csr');v=np.concatenate(vals)
 W=np.zeros(N)if soft_weight is None else soft_weight.ravel();si=np.flatnonzero(W>0);K=len(si);sh=U if soft_hi is None else soft_hi.ravel();sig=np.zeros(N)if soft_sigma is None else soft_sigma.ravel()
 if K:
  E=eye(K,format='csr');O=csr_matrix((K,K));M=hstack([M,csr_matrix((M.shape[0],2*K))],format='csr');M=vstack([M,hstack([A[si],-E,O]),hstack([A[si],O,-E])],format='csr');v=np.r_[v,sh[si]-Zf[si],sh[si]-sig[si]-Zf[si]]
 if first_q is not None:
  if np.any(np.asarray(first_q)<-1e-7):return None
  fixed=[(max(0.,float(q)),max(0.,float(q)))for q in first_q]
 else:fixed=[]
 pf=pat.ravel();bounds=fixed+[(0.,None)if pf[i] else (0.,0.)for i in range(len(fixed),N)]+[(0.,None)]*(2*K)
 target=np.minimum(upper,sh.reshape(H,n));ret=np.zeros((H,G))
 for g,w in enumerate(areas):ret[:,g]=np.r_[cur[group==g]@w,target[:-1,group==g]@w]
 mix=R*ret+(1-R)*outside;per=we[:,None]*(fan*P*P*(2-R)+np.maximum(0.,mix-S)/COP);cost=(per[:,group]/np.maximum(target-sat,.2)).ravel()
 if K:cost=np.r_[cost,.5*W[si],.5*W[si]]
 try:r=linprog(cost,A_ub=M,b_ub=v,bounds=bounds,method='highs-ds',options={'maxiter':600})
 except (ValueError,TypeError,ArithmeticError):return None
 if not r.success or not np.isfinite(r.x).all():return None
 q=r.x[:N].reshape(H,n);T=Z+np.asarray(A@q.ravel()).reshape(H,n)
 for g,w in enumerate(areas):ret[:,g]=np.r_[cur[group==g]@w,T[:-1,group==g]@w]
 mix=R*ret+(1-R)*outside;sup=np.minimum(S,mix);den=T-sup[:,group];flow=q/np.maximum(den,.1);flow[~pat]=0.;valid=np.isfinite(flow).all() and np.all(T<=upper+2e-6)and np.all(T>=lower-2e-6)and np.all(flow[pat]>=amin[pat]-3e-6)and np.all(flow<=amax+3e-6)and np.all(np.abs(q[~pat])<1e-6)
 energy=0.
 for g in range(G):
  a=flow[:,group==g].sum(1);valid&=np.all(a<=caps[g]+1e-6);energy+=float(we@(a*(fan*P[:,g]**2*(2-R[:,g])+np.maximum(0.,mix[:,g]-S[:,g])/COP)))
 if not valid:return None
 Tf=T.ravel();comfort=float(W@(.5*np.maximum(0.,Tf-sh)+.5*np.maximum(0.,Tf+sig-sh)))
 return dict(cost=energy+comfort,energy=energy,comfort=comfort,temperature=T,q=q,flow=flow,patterns=patterns.copy(),sat=S.copy(),recirc=R.copy(),pressure=P.copy())
