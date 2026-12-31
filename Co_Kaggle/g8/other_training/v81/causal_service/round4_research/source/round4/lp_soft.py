"""LP with expected occupancy-weighted comfort cost, a hard temperature
safety envelope, and explicit future thermal debt. Forecast occupancy weights
must be provided by causal public observations, normalized building-wide.
"""
import numpy as np
from scipy.optimize import linprog
from round4.lp_thermal import eval_plan

def solve_soft(z,A,pat,S,R,peak,area,out,cur,we,fan,COP,air_cap,AIR,dmin,upper,lower,first_q=None,terminal_extra=None,objective='energy',q_anchor=None,soft_hi=None,soft_weight=None,soft_sigma=None):
 H,n=z.shape;N=H*n;mflat=np.asarray(pat,bool).repeat(n);Z=z.ravel();I=np.eye(N);L=np.asarray(lower,float).ravel();U=np.asarray(upper,float).ravel();Sx=np.repeat(S,n);mn=AIR*peak*dmin;mx=AIR*peak;loair=np.repeat(mn,n);hiair=np.repeat(mx,n);ix=np.flatnonzero(mflat)
 # Add two hot-discomfort variables per occupied room-time, one for mean and
 # one for the hotter uncertainty scenario. Cold side stays hard.
 W=np.zeros(N)if soft_weight is None else np.asarray(soft_weight,float).ravel();si=np.flatnonzero(W>0);K=len(si);sh=np.asarray(soft_hi,float).ravel() if soft_hi is not None else U;sg=np.asarray(soft_sigma,float).ravel()if soft_sigma is not None else np.zeros(N)
 mats=[A,-A,(I-hiair[:,None]*A)[ix],(-I+loair[:,None]*A)[ix]];vals=[U-Z,Z-L,(hiair*(Z-Sx))[ix],(-loair*(Z-Sx))[ix]]
 capmat=np.zeros((H,N));lowtemp=np.asarray(lower,float)
 for t in range(H):
  if pat[t]:capmat[t,t*n:(t+1)*n]=1/np.maximum(lowtemp[t]-S[t],.2)
 mats.append(capmat[pat]);vals.append(np.full(pat.sum(),air_cap))
 if terminal_extra is not None:
  mat,b=terminal_extra;mats.append(mat);vals.append(b)
 M=np.vstack(mats);v=np.concatenate(vals)
 if K:
  M=np.hstack([M,np.zeros((M.shape[0],2*K))]);eye=np.eye(K);zero=np.zeros((K,K));M=np.vstack([M,np.hstack([A[si],-eye,zero]),np.hstack([A[si],zero,-eye])]);v=np.r_[v,sh[si]-Z[si],sh[si]-sg[si]-Z[si]]
 if first_q is not None:
  if np.any(np.asarray(first_q)<-1e-7):return None
  fixed=[(max(0.,float(q)),max(0.,float(q))) for q in first_q]
 else:fixed=[]
 bounds=fixed+[(0.,None)if mflat[i] else (0.,0.) for i in range(len(fixed),N)]+[(0.,None)]*(2*K)
 target=np.minimum(np.asarray(upper),np.broadcast_to(sh.reshape(H,n),(H,n))) if q_anchor is None else np.asarray(q_anchor)
 ret=np.r_[float(cur@area),target[:-1]@area];mix=R*ret+(1-R)*out;supply=np.minimum(S,mix);per_air=we*(fan*peak*peak*(2-R)+np.maximum(0.,mix-S)/COP);cost=(per_air[:,None]/np.maximum(target-supply[:,None],.2)).ravel()
 if K:cost=np.r_[cost,.5*W[si],.5*W[si]]
 try:r=linprog(cost,A_ub=M,b_ub=v,bounds=bounds,method='highs-ds',options={'maxiter':350})
 except (ValueError,TypeError,ArithmeticError):return None
 if not r.success or not np.isfinite(r.x).all():return None
 q=r.x[:N].reshape(H,n);e=eval_plan(z,A,q,S,R,peak,pat,area,out,cur,we,fan,COP,air_cap,mn,mx,upper,lower)
 if not e['valid']:return None
 T=e['temperature'].ravel();dis=float(np.dot(W,.5*np.maximum(0.,T-sh)+.5*np.maximum(0.,T+sg-sh)));e['energy_cost']=e['cost'];e['comfort_cost']=dis;e['cost']+=dis;e.update(pattern=pat.copy(),sat=S.copy(),recirc=R.copy(),pressure=peak.copy(),linear_cost=float(r.fun));return e
