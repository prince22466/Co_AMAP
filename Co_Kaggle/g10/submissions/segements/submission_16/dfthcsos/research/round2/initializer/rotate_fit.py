"""Refine an original grouped FeMoCo seed by alternating gauge rotation and CP fitting."""
import argparse,json
from pathlib import Path
import numpy as np
from group_init import pairs,dyads,fit_group,pivoted_target

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--target",type=Path,required=True);p.add_argument("--seed",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True);p.add_argument("--rounds",type=int,default=5)
 p.add_argument("--maxiter",type=int,default=60);a=p.parse_args()
 info=json.loads((a.seed.parent/"receipt.json").read_text())
 with np.load(a.seed,allow_pickle=False) as data: params={k:np.array(data[k]) for k in data.files}
 U=params['U'];W=params['W'];R,B,C=W.shape;n=U.shape[-1]
 idx=np.array(info['groups']).ravel()
 with np.load(a.target,allow_pickle=False) as data: e=data['eval'];v=data['evec']
 target=(v*e)@v.T
 if info['mode']=='eigen':
  raw=np.sqrt(np.clip(e[:R*C],0,None))[:,None]*v[:,:R*C].T
 else:
  raw=pivoted_target(e,v,R*C)
 base=raw[idx]
 index=pairs(n)
 curr=(W.swapaxes(1,2)@dyads(U,index)).reshape(R*C,-1)
 record=[]
 a.out.mkdir(exist_ok=True,parents=True)
 best=float('inf')
 for it in range(a.rounds+1):
  # Solve orthogonal Procrustes exactly. This changes neither the reference
  # nor the actual seed's Gram approximation; it only rotates the next
  # fitting target among K equivalent spectral factor bases.
  A,S,Bv=np.linalg.svd(curr@base.T,full_matrices=False)
  oriented=(A@Bv)@base
  e2=float(np.linalg.norm(curr.T@curr-target))
  f2=float(np.linalg.norm(curr-oriented))
  record.append(dict(round=it,error_2=e2,fit_fro=f2))
  print(json.dumps(record[-1]),flush=True)
  if e2<best:
   best=e2
   params.update(U=U,W=W,H2_I=np.zeros((R,C)))
   np.savez_compressed(a.out/"seed.npz",**params)
  if it==a.rounds: break
  up=[];wp=[];fp=[]
  for g in range(R):
   u,w,_,f,z=fit_group(U[g],oriented[g*C:(g+1)*C],a.maxiter,index)
   up.append(u);wp.append(w);fp.append(f)
  U=np.array(up);W=np.array(wp);curr=np.vstack(fp)
 out={"series":record,"shape":[R,B,C],"rounds":a.rounds,"iters":a.maxiter,"best_error_2":best}
 (a.out/"receipt.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":main()
