"""Finite candidate upper bound via explicit verified clique partitions."""
import argparse,hashlib,itertools as it,math,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .ports import rotor,pool
def strict_conflicts(q,mg=2e-8):
 tree=cKDTree(q[:,:2]);i,j=tree.query_pairs(math.sqrt(2)+1e-8,output_type='ndarray').T
 p=q[:,:2];a=q[:,2];c,s=np.cos(a),np.sin(a);u=np.column_stack((c,s));v=np.column_stack((-s,c));d=p[i]-p[j]
 axes=np.stack((u[i],v[i],u[j],v[j]),axis=1)
 sep=np.max(abs(np.einsum('nk,nak->na',d,axes)),axis=1);k=.5*(1+abs(np.cos(a[i]-a[j]))+abs(np.sin(a[i]-a[j])))
 return np.column_stack((i[sep<k-mg],j[sep<k-mg]))
def ints(x):
 while x:
  t=x&(-x);yield t.bit_length()-1;x^=t
def cover(q,rng):
 n=len(q);E=strict_conflicts(q);m=[0]*n
 for a,b in E:
  a=int(a);b=int(b);m[a]|=1<<b;m[b]|=1<<a
 d=np.array([v.bit_count() for v in m]);opt=None
 for k in range(16):
  order=list(map(int,np.argsort((1 if k<9 else -1)*d+(0 if not k else .5+2*(k%6))*rng.gumbel(size=n))))
  live=(1<<n)-1;G=[]
  for j in order:
   if not (live>>j)&1:continue
   live^=1<<j;C=[j];ix=m[j]&live
   while ix:
    if k%4==0:
     v=max(ints(ix),key=lambda v:(m[v]&ix).bit_count())
    elif k%4==1:
     v=min(ints(ix),key=lambda v:(m[v]&live).bit_count())
    else:
     v=max(ints(ix),key=lambda v:(m[v]&ix).bit_count()/(1+(m[v]&live).bit_count())**(.03*(k-2)))
    C.append(v);live^=1<<v;ix&=m[v]
   G.append(C)
  if opt is None or len(G)<len(opt):opt=G
 p=sorted(j for g in opt for j in g);assert p==list(range(n))
 assert all((m[a]>>b)&1 for g in opt for a,b in it.combinations(g,2))
 return opt,len(E)
def main():
 a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('out',type=Path);z=a.parse_args();blob=z.input.read_bytes();data=json.loads(blob);out=[]
 ranked=sorted([p for p in data if p['L']>10],key=lambda p:-p['arms']['open']['n'])[:2]
 for z0,d in enumerate(ranked):
  L=d['L'];deg=d['theta'];a=math.radians(deg);core,opt=rotor(L,d['m'],a,d['row_shift'],{tuple(x) for x in d['notches']})
  P,locked,A,B=pool(core,opt,L,d['m'],a);C,E=cover(P,np.random.default_rng(23+z0));o=dict(theta=deg,notches=d['notches'],candidate_count=len(P),sphere_radius=.5,strict_conflict_edges=E,finite_pose_upper_count=len(core)+len(C),incumbent=d['arms']['open']['n'],partition=C)
  out.append(o);z.out.write_text(json.dumps(dict(receipt_sha256=hashlib.sha256(blob).hexdigest(),cases=out),indent=2))
  print(deg,len(P),o['finite_pose_upper_count'],o['incumbent'],flush=True)
if __name__=='__main__':main()
