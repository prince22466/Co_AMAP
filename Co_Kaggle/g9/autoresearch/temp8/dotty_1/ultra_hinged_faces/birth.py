"""Certified small rotations create near-coincident new separating facets on aligned pairs."""
import argparse,hashlib,itertools as it,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array,vstack
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from .hardhinge import PIN,PAD,Model,normalize,share,norm

def lp(a,M,N,x,trust,cap,extra=None,q=None,oldfail=None):
 i,j=M.i,M.j;p=len(i);n=len(a)
 u=norm(a);v=norm(a+np.pi/2)
 H=.5*(abs(np.einsum('nk,nk->n',N,u[i]))+abs(np.einsum('nk,nk->n',N,v[i]))+abs(np.einsum('nk,nk->n',N,u[j]))+abs(np.einsum('nk,nk->n',N,v[j])))
 w=.5*(abs(np.cos(a))+abs(np.sin(a)))
 if extra:
  index,pad=extra;H=H+np.where((i==index)|(j==index),pad,0.);w[index]+=pad
 r=np.r_[np.repeat(np.arange(p),4),np.repeat(p+np.arange(2*n),2)]
 c=np.r_[np.column_stack((2*i,2*i+1,2*j,2*j+1)).ravel(),np.column_stack((np.arange(2*n),np.repeat(2*n,2*n))).ravel()]
 z=np.r_[np.column_stack((N,-N)).ravel(),np.tile([1,-1],2*n)]
 A=coo_array((z,(r.astype(np.int32),c.astype(np.int32))),shape=(p+2*n,2*n+1)).tocsc()
 B=np.r_[-H-PAD,-np.repeat(w+PAD,2)]
 if oldfail is not None:
  e,V=oldfail;ii=i[e];jj=j[e]
  h=.5*(abs(V@u[ii])+abs(V@v[ii])+abs(V@u[jj])+abs(V@v[jj]))
  R=np.zeros(2*n+1);R[2*ii:2*ii+2]=-V;R[2*jj:2*jj+2]=V
  A=vstack([A,R],format='csc');B=np.r_[B,h-1e-6]
 XX=x[:,:2].ravel();lb=np.maximum(np.repeat(w+PAD,2),XX-trust);ub=XX+trust
 if np.any(lb>ub):return None
 E=Y=None
 if q is not None:
  e,V=q
  p0,p1=i[e],j[e];S=np.vstack((N[e],V))
  Y=.5*(abs(S@u[p0])+abs(S@v[p0])+abs(S@u[p1])+abs(S@v[p1]))+PAD
  E=np.zeros((2,2*n+1));E[:,2*p0:2*p0+2]=-S;E[:,2*p1:2*p1+2]=S
 res=linprog(M.obj,A_ub=A,b_ub=B,A_eq=E,b_eq=Y,bounds=[*zip(lb,ub),(0,cap)],method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success:return None
 f=float(np.min(B-A@res.x));eq=float(np.max(abs(E@res.x-Y))) if q else 0.
 if min(f,-eq)<-2e-9:return None
 return np.column_stack((res.x[:-1].reshape(-1,2),a)),float(res.fun),f,eq

def endpoint(record):
 C=share(record[0]);assert C['side'] is not None,record
 return C

def tryone(x,M,N,e,k,d,L):
 a=M.a.copy()
 # Each corner point travels at most radius*|angle|, for every intermediate angle.
 allowance=math.sqrt(.5)*abs(d)
 cushion=lp(a,M,N,x,.26,L+.085,extra=(k,allowance))
 if cushion is None:return dict(blocked='insufficient swept-radius clearance')
 z=cushion[0].copy();z[k,2]+=d
 C=share(z);assert C['side'] is not None
 t=a.copy();t[k]+=d
 V=norm(t[k]+np.arange(4)*np.pi/2);new=V[np.argmax(V@N[e])]
 if abs(np.linalg.det(np.vstack((new,N[e]))))<1e-8:return dict(blocked='coincident facet')
 h=lp(t,M,N,z,.22,L+.085,q=(e,new))
 if h is None:return dict(blocked='continuous rotation possible but hinge not reachable within trust')
 branch=N.copy();branch[e]=new
 O=lp(t,M,branch,h[0],.30,L+.085)
 if O is None:return dict(blocked='new facet LP outside trust region')
 old=lp(t,M,N,h[0],.30,L+.085)
 def gap(p):
  i,j=M.i[e],M.j[e];p0,p1=p[i],p[j]
  t=p[:,2];u=norm(t);v=norm(t+np.pi/2)
  H=.5*(abs(N[e]@u[i])+abs(N[e]@v[i])+abs(N[e]@u[j])+abs(N[e]@v[j]))
  return float(N[e]@(p1[:2]-p0[:2])-H)
 result=dict(physically_safe=True,rotated_tile=k,delta=d,
  radius_allowance=allowance,cushion_guard=float(cushion[2]),hinge_guard=h[2],hinge_eq_error=h[3],new_guard=O[2],
  cushion=endpoint(cushion),rotated=C,hinge=endpoint(h),new_endpoint=endpoint(O),old_face_gap_on_final=gap(O[0]),
  old_face_endpoint=endpoint(old) if old else None)
 return result
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));a.add_argument('--nlist',default='65,71');z=a.parse_args();d=z.baseline
 assert hashlib.sha256(d.read_bytes()).hexdigest()==PIN;D=dict(groups(d));out=[]
 for n in map(int,z.nlist.split(',')):
  L=float(verify((n,D[n]))[2]);p=normalize(D[n]);M=Model(p[:,2]);B=M.choices(p[:,:2]);x,_,du,*_=M.run(B);N=M.uv[np.arange(M.P),B]
  aligned=abs(np.sin(2*(M.a[M.i]-M.a[M.j])))<1e-8
  # Only aligned contact pairs; the controls share the same exact geometry filter.
  good=(np.einsum('nk,nk->n',x[M.j,:2]-x[M.i,:2],N)-M.h<.006)&aligned
  active=sorted(np.flatnonzero(good&(du>1e-8)),key=lambda i:-du[i])[:4]
  rest=list(np.flatnonzero(good&(du<=1e-8)))
  match=[]
  for e in active:
   if not rest:break
   k=min(range(len(rest)),key=lambda j:abs(np.linalg.norm(x[M.j[e],:2]-x[M.i[e],:2])-np.linalg.norm(x[M.j[rest[j]],:2]-x[M.i[rest[j]],:2])))
   match.append(int(rest.pop(k)))
  R=dict(n=n,reference=L,stress_aligned_edges=[int(x)for x in active],matched_edges=match,records=[]);out.append(R)
  for label,edges in [('dual',active),('matched',match)]:
   for e in edges:
    for s,k in it.product([-.019,.019],[M.i[e],M.j[e]]):
     C=tryone(x,M,N,int(e),int(k),s,L);R['records'].append(dict(arm=label,edge=int(e),**C));z.out.write_text(json.dumps(out,indent=2))
  z.out.write_text(json.dumps(out,indent=2))
  for label in ('dual','matched'):
   a=[t for t in R['records'] if t['arm']==label and t.get('new_endpoint')];print(n,label,len(a),min([v['new_endpoint']['side'] for v in a]or[None]),flush=True)
if __name__=='__main__':main()
