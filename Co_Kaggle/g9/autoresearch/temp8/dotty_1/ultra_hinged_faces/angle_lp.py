"""Angle-coordinate descent with exact feasible LP translations at every accepted step."""
import argparse,hashlib,math,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from .hardhinge import PIN,Model,normalize,share,norm
from .birth import lp
def refine(X,M,N,e,old,hold,L,steps=(.012,.003,.0008),nnear=6):
 i,j=M.i,M.j;a=X[:,2].copy()
 vec=norm(np.column_stack([a[i]+t*np.pi/2 for t in range(4)]+[a[j]+t*np.pi/2 for t in range(4)]))
 scores=np.einsum('nk,nak->na',N,vec);key=np.argmax(scores,axis=1);owners=np.where(key<4,i,j);bits=scores[np.arange(M.P),key]>1-1e-12
 theta=np.arctan2(N[:,1],N[:,0]);orig=a.copy()
 def fit(b):
  N1=norm(theta+np.where(bits,b[owners]-orig[owners],0.))
  return lp(b,M,N1,X,.14,L+.07,oldfail=(e,old) if hold else None)
 z=fit(a);assert z is not None
 p=len(X);u,v=i[e],j[e];near=np.minimum(np.linalg.norm(X[:,:2]-X[u,:2],axis=1),np.linalg.norm(X[:,:2]-X[v,:2],axis=1))
 ids=list(np.argsort(near)[:nnear]);accepted=[];tested=0
 for step in steps:
  for k in ids:
   best=z;sign=0;a0=a[k]
   for s in (-1,1):
    a[k]=a0+s*step;p1=fit(a);tested+=1
    if p1 is not None and p1[1]<best[1]-1e-8:best=p1;sign=s
   a[k]=a0+sign*step
   if sign:z=best;accepted.append([int(k),float(sign*step),float(z[1])])
 return dict(kept_break=hold,tested=tested,accepted=accepted,witness=share(z[0]))
def main():
 a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();blob=z.baseline.read_bytes();assert hashlib.sha256(blob).hexdigest()==PIN;D=dict(groups(z.baseline));out=[]
 for r in json.loads(z.input.read_text()):
  n=r['n'];p=normalize(D[n]);M=Model(p[:,2]);B=M.choices(p[:,:2]);N=M.uv[np.arange(M.P),B]
  opts=[q for q in r['records'] if q.get('new_endpoint') and q['old_face_gap_on_final']<-1e-6]
  for q in opts:
   X=np.array(q['new_endpoint']['rows'],float);e,k=q['edge'],q['rotated_tile']
   NN=N.copy();U=norm(X[k,2]+np.arange(4)*np.pi/2);NN[e]=U[np.argmax(U@N[e])]
   for hold in (False,True):
    y=refine(X,M,NN,e,N[e],hold,r['reference'])
    out.append(dict(n=n,edge=e,arm=q['arm'],tile=k,delta=q['delta'],**y));z.out.write_text(json.dumps(out,indent=2))
    print(n,e,q['arm'],hold,len(y['accepted']),y['witness']['side'],flush=True)
if __name__=='__main__':main()
