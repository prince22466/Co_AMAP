"""One small step sweep from each arm's already verified nearest repaired width."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from .hardhinge import PIN,Model,normalize,norm
from .angle_lp import refine
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();d=z.dir
 base=z.baseline.read_bytes();assert hashlib.sha256(base).hexdigest()==PIN;D=dict(groups(z.baseline))
 work=json.loads((d/'nonlinear_repair.json').read_text());birth=json.loads((d/'birth.json').read_text());out=[]
 for tag in ('dual','matched'):
  opts=[q for q in work if q['arm']==tag and q['enforced_face_change'] and q.get('witness',{}).get('side')]
  chosen=min(opts,key=lambda x:x['witness']['side']);n=chosen['n'];e,k=chosen['edge'],chosen['tile']
  p=normalize(D[n]);M=Model(p[:,2]);B=M.choices(p[:,:2]);N=M.uv[np.arange(M.P),B];i,j=M.i,M.j
  born=next(z for z in birth if z['n']==n);q=next(w for w in born['records'] if w.get('physically_safe') and w['arm']==tag and w['edge']==e and w['rotated_tile']==k and w['delta']==chosen['delta'])
  X=np.array(q['new_endpoint']['rows'],float);A=X[:,2];Y=np.array(chosen['witness']['rows'],float);a=Y[:,2]
  N0=N.copy();U=norm(A[k]+np.arange(4)*np.pi/2);N0[e]=U[np.argmax(U@N[e])]
  opt=norm(np.column_stack([A[i]+t*np.pi/2 for t in range(4)]+[A[j]+t*np.pi/2 for t in range(4)]))
  scores=np.einsum('nk,nak->na',N0,opt);key=np.argmax(scores,axis=1);owners=np.where(key<4,i,j);bits=scores[np.arange(M.P),key]>1-1e-12
  phi=np.arctan2(N0[:,1],N0[:,0]);NN=norm(phi+np.where(bits,a[owners]-A[owners],0.))
  res=refine(Y,M,NN,e,N[e],True,born['reference'],steps=(.001,.00025,.00006),nnear=12)
  out.append(dict(n=n,edge=e,arm=tag,previous=chosen['witness']['side'],**res));(d/'tighten.json').write_text(json.dumps(out,indent=2))
  print(tag,len(res['accepted']),res['witness']['side'],flush=True)
if __name__=='__main__':main()
