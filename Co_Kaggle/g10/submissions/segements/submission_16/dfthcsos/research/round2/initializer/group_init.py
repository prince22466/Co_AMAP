"""Original FeMoCo compact seed via spectral/pivoted Gram factors + grouped variable projection."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment, minimize


def pairs(n):
 i,j=np.tril_indices(n)
 return i,j,np.where(i==j,1.,np.sqrt(2.))


def unpack(p,n,index):
 i,j,d=index
 x=np.empty((*p.shape[:-1],n,n),dtype=float)
 x[...,i,j]=x[...,j,i]=p/d
 return x


def pack(x,index):
 i,j,d=index
 return x[...,i,j]*d


def dyads(u,index):
 i,j,d=index
 return u[...,i]*u[...,j]*d


def pivoted_target(e,v,k):
 """Greedy diagonal-pivoted Cholesky of the PSD part, avoiding N**4."""
 G=(v*np.maximum(e,0))@v.T
 L=np.empty((k,len(e)),dtype=float)
 diag=np.diag(G).copy()
 for j in range(k):
  q=int(np.argmax(diag))
  col=G[q]
  if j:
   col=col-L[:j,q]@L[:j]
  L[j]=col/np.sqrt(diag[q])
  diag-=L[j]**2
 return L


def partition(F, width, n, index, B, fit_weight, num_frames=72):
 """Balance samples across promising nonlinear diagonal frames by min cost."""
 R=F.shape[0]//width
 Fnorm=np.linalg.norm(F,axis=1)
 X=unpack(F,n,index)
 pivots=np.argsort(Fnorm)[::-1][:max(num_frames,2*R)]
 # Scoring matrix is weighted squared projection onto each frame's first B
 # dyads. Orthogonality makes this an actual projection, not a dot surrogate.
 frames=[]
 for p in pivots:
  eigen,v=np.linalg.eigh(X[p])
  rows=v[:,np.argsort(-np.abs(eigen))[:B]].T
  frames.append(rows)
 frames=np.array(frames)
 capture=(dyads(frames,index) @ F.T)
 capture=np.sum(capture**2,axis=1)*fit_weight[None,:]**2
 single=np.argmax(capture.sum(axis=1))
 centers=[int(single)]
 covered=capture[single].copy()
 for _ in range(1,R):
  scores=np.maximum(capture-covered,0).sum(axis=1)
  scores[centers]=-1.
  k=int(np.argmax(scores))
  centers.append(k)
  covered=np.maximum(covered,capture[k])
 prev=-1.
 for _ in range(4):
  slots=np.repeat(np.asarray(centers),width)
  r,c=linear_sum_assignment(-capture[slots])
  assert np.all(r==np.arange(len(r)))
  by=c.reshape(R,width)
  val=capture[slots,c].sum()
  if val<=prev+1e-10: break
  prev=val
  keep=(by.copy(),frames[centers].copy(),pivots[centers].copy())
  for j,group in enumerate(by):
   centers[j]=int(np.argmax(capture[:,group].sum(axis=1)))
 return keep


def fit_group(U0,X,budget,index):
 """Fit a shared bank of unit orbital vectors to weighted symmetric modes."""
 n=U0.shape[-1]
 Xmat=unpack(X,n,index)
 ntarget=np.linalg.norm(X)**2
 ridge=1e-9
 B=U0.shape[0]
 ident=np.eye(B)
 def obj(flat,return_vars=False):
  U=flat.reshape(U0.shape)
  norm=np.linalg.norm(U,axis=1,keepdims=True)
  if np.any(norm<1e-15): raise ValueError("Degenerate mode basis")
  u=U/norm
  dots=u@u.T
  G=dots**2
  p=dyads(u,index)
  t=p@X.T
  w=solve(G+ridge*ident,t,assume_a='pos',check_finite=False)
  fit=w.T@p
  if return_vars: return u,w,fit
  variance=np.linalg.norm(fit-X)**2 + ridge*np.linalg.norm(w)**2
  term1=((w@w.T)*dots)@u
  term2=np.einsum('bc,cij,bj->bi',w,Xmat,u,optimize=True)
  d=4*(term1-term2)
  d=(d-u*np.sum(u*d,axis=1,keepdims=True))/norm
  return variance/ntarget,d.ravel()/ntarget
 ini=obj(U0.ravel(),True)
 if budget:
  r=minimize(obj,U0.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=budget, ftol=1e-13,gtol=1e-8,maxcor=12))
  u,w,fit=obj(r.x,True)
  info=dict(nit=int(r.nit),nfev=int(r.nfev),message=str(r.message))
 else:
  u,w,fit=ini
  info=dict(nit=0,nfev=0,message="initial only")
 info.update(initial_fro=float(np.linalg.norm(ini[2]-X)),final_fro=float(np.linalg.norm(fit-X)),X_weighted_fro=np.sqrt(ntarget))
 return u,w,ini[2],fit,info


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--target",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 p.add_argument("--R",type=int,required=True)
 p.add_argument("--B",type=int,required=True)
 p.add_argument("--C",type=int,required=True)
 p.add_argument("--seed",choices=("eigen","pivoted"),default="eigen")
 p.add_argument("--maxiter",type=int,default=30)
 p.add_argument("--weight",type=float,default=.5)
 a=p.parse_args()
 with np.load(a.target,allow_pickle=False) as target:
  e=target['eval'];v=target['evec']; n=len(target['shift']);s=target['shift'];beta=float(target['beta'])
 d=a.R*a.C
 index=pairs(n)
 full_gram=(v*e)@v.T
 if a.seed=="eigen":
  F=np.sqrt(np.clip(e[:d],0,None))[:,None]*v[:,:d].T
 else:
  F=pivoted_target(e,v,d)
 Fgram=F.T@F
 exact_rank_seed_error=float(np.linalg.norm(Fgram-full_gram))
 print("raw spectral/pivoted seed error",exact_rank_seed_error,flush=True)
 fweights=np.linalg.norm(F,axis=-1)**(2*a.weight)
 select,frames,centers=partition(F,a.C,n,index,a.B,fweights)
 W=[];U=[];before=[];after=[];logs=[]
 for g,idx in enumerate(select):
  start=perf_counter()
  fw=fweights[idx]
  u,w,origin,fit,log=fit_group(frames[g],F[idx]*fw[:,None],a.maxiter,index)
  U.append(u);W.append(w/fw[None,:])
  before.append(origin/fw[:,None]);after.append(fit/fw[:,None])
  log.update(group=g,anchor_index=int(centers[g]),seconds=perf_counter()-start)
  print(json.dumps(log),flush=True);logs.append(log)
 initial=np.vstack(before);final=np.vstack(after)
 pre_error=float(np.linalg.norm(initial.T@initial-full_gram))
 final_error=float(np.linalg.norm(final.T@final-full_gram))
 W=np.array(W);U=np.array(U)
 print("bundle error initial/final",pre_error,final_error,flush=True)
 a.out.mkdir(exist_ok=True,parents=True)
 i,j,_=index
 fixed_h1=np.float32(beta+.5*np.trace(s))
 np.savez_compressed(a.out/"seed.npz",U=U,W=W,H2_I=np.zeros((a.R,a.C)),H1_I=fixed_h1,Hsym_lower=s[i,j].astype(np.float32))
 info=dict(shape=[a.R,a.B,a.C],mode=a.seed,weight=a.weight,maxiter=a.maxiter,
           spectral_or_pivoted_oracle_error=exact_rank_seed_error,
           initial_integral_error=pre_error,fitted_integral_error=final_error,
           passes_two_body_gate=bool(final_error<=.02),groups=select.tolist(),diagnostics=logs)
 (a.out/"receipt.json").write_text(json.dumps(info,indent=2)+"\n")

if __name__=="__main__": main()
