"""Fresh C=1 FeMoCo spectral double-factor positive control, no circuit claim."""
from __future__ import annotations
import argparse,json
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from dfthcsos.verify import SubmissionInputs,evaluate_words,heuristic_costs,passes_accuracy
from dfthcsos.scoreinfra.reference import check_fcidump,load_reference,load_fixed_shifts,UPPER_ENERGY
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from group_init import pairs,pack,unpack


def tree(n):
 return np.array([((i-1)//2,i) for i in range(1,n)],dtype=np.int64)


def encode(U,edges,b):
 vec=np.asarray(U,dtype=float).copy()
 out=np.empty((len(U),len(edges)),dtype=np.int64)
 for k in range(len(edges)-1,-1,-1):
  p,c=edges[k]
  ph=np.arctan2(vec[:,c],vec[:,p])
  out[:,k]=np.rint(ph/np.pi*(1<<(b-1))).astype(np.int64)%(1<<b)
  vec[:,p]=np.hypot(vec[:,p],vec[:,c]);vec[:,c]=0.
 return out


def h1_evaluation(a,w,X,x0,ecore,eta,beta,upper,spectral_weight=0):
 H=x0-np.einsum("a,aij->ij",a,X,optimize=True)
 e,U=np.linalg.eigh(H)
 pos=U[:,e>0];neg=U[:,e<0]
 Pn=neg@neg.T;Signed=(pos@pos.T)-Pn
 h1=np.linalg.norm(e,ord=1)
 l1=np.abs(w).sum(axis=1)
 wi=a+w.sum(axis=1)
 h2=.25*np.sum((l1+np.abs(wi))**2)
 gap=upper-ecore+eta*beta+h1-e.sum()+.5*np.dot(a,a)
 Lambda=h1+h2
 g_gap=a+2*np.einsum("aij,ij->a",X,Pn,optimize=True)
 g_lambda=-np.einsum("aij,ij->a",X,Signed,optimize=True)+.5*(l1+np.abs(wi))*np.sign(wi)
 return gap,Lambda,e,U,g_gap+spectral_weight*g_lambda


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--target",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 p.add_argument("--R",type=int,default=344);p.add_argument("--B",type=int,default=76)
 p.add_argument("--bits",type=int,nargs="+",default=[12,13,14]);args=p.parse_args()
 args.out.mkdir(exist_ok=True,parents=True)
 data=load_reference(check_fcidump()); fixed=load_fixed_shifts()
 n=data["orbitals"];i,j,mult=pairs(n)
 S=symmetric_from_lower(fixed["Hsym_lower"],n).astype(float)
 beta=float(fixed["H1_I"])-.5*np.trace(S)
 ref=SubmissionInputs(None,fixed,data,np.zeros((1,1,1)),np.zeros((1,1)),S,beta,UPPER_ENERGY)
 with np.load(args.target,allow_pickle=False) as z: D=z['eval'];V=z['evec']
 F=np.sqrt(np.clip(D[:args.R],0,None))[:,None]*V[:,:args.R].T
 lamb,Q=np.linalg.eigh(unpack(F,n,(i,j,mult)))
 order=np.argsort(np.abs(lamb),axis=-1)[:,::-1][:,:args.B]
 w=np.take_along_axis(lamb,order,axis=1)
 U=np.take_along_axis(Q,order[:,None,:],axis=-1).transpose(0,2,1).copy()
 edges=tree(n)
 x0=ref.ref["h1_thc"]-.5*ref.ref["electrons"]*ref.S+ref.beta_1*np.eye(n)
 metrics=[]
 for b in args.bits:
  uwords=encode(U.reshape(-1,n),edges,b)
  out= reconstruct_u_vectors(uwords / float(1<<(b-1)),edges).reshape(args.R,args.B,n)
  X=np.einsum("rb,rbi,rbj->rij",w,out,out,optimize=True)
  const=(w,X,x0,ref.ref['ecore'],ref.ref['electrons'],ref.beta_1,ref.energy_upper)
  best=None
  for s in (0.,0.005,.02,.1,1.):
   def opt(a):
    g,l,_,_,dq=h1_evaluation(a,*const,spectral_weight=s)
    return g+s*l,dq
   a=minimize(opt,-w.sum(axis=1),jac=True,method="L-BFGS-B",options=dict(maxiter=120,ftol=1e-12,gtol=1e-7)).x
   g,l,e,cols,_=h1_evaluation(a,*const)
   # Keep a nonzero margin above the competition gap gate and stay on normal
   # (gap much smaller than raw norm) physical branch. Move towards zero W
   # continuously rather than manufacturing a near-cancelling large gap.
   if g<=3.922:
    aa=np.zeros_like(a);gz,*_=h1_evaluation(aa,*const)
    if gz<=3.922:
     continue
    for _ in range(40):
     mid=.5*(aa+a)
     gg,*_=h1_evaluation(mid,*const)
     if gg>3.922: aa=mid
     else: a=mid
    a=aa;g,l,e,cols,_=h1_evaluation(a,*const)
   if not (l>49 and 3.914898<g<l): continue
   le=float(np.sqrt(g*(2*l-g)))
   if best is None or le<best[0]: best=le,a.copy(),cols.copy(),g,l,s
  if best is None:
   a=np.zeros(args.R);g,l,e,cols,_=h1_evaluation(a,*const);s=None
  else:
   le,a,cols,g,l,s=best
  words=np.vstack([encode(cols.T,edges,b),uwords])
  par=dict(U=U,W=w[:,:,None],H2_I=(a+w.sum(axis=1))[:,None],
           H1_I=ref.params['H1_I'],Hsym_lower=ref.params['Hsym_lower'])
  cand=replace(ref,params=par,w=w[:,:,None],W=a[:,None],factorization_file=None)
  m=evaluate_words(cand,words,edges,b)
  h=heuristic_costs(n,args.R,args.B,1,b)
  report=dict(R=args.R,B=args.B,C=1,brot=b,weight=s,metrics=m,passed_chemistry=passes_accuracy(m),
              free_angle_J1_floor=float(h['toffoli']*(h['qubits']+b)*m['lambda_eff']),
              quantum_circuit_status="none; word-metric evaluation only")
  print(json.dumps(report),flush=True);metrics.append(report)
  if report['passed_chemistry']: np.savez_compressed(args.out/f"b{b}.npz",**par,tree_edges=edges,angle_words=words)
  (args.out/"receipt.json").write_text(json.dumps(metrics,indent=2)+"\n")

if __name__=="__main__":main()
