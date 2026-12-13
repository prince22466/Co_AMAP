"""Complementary-slackness driven physically legal facet changes in a fixed-angle arrangement."""
import argparse,hashlib,itertools as it,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array
from ..ultra_transfer.experiment import routes
from ..insert_configuration import fixed_vertices
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
PAD=8e-8
def share(p):
    rows=[tuple(repr(float(t)) for t in s) for s in p]
    sides=routes(rows)
    return dict(rows=rows,route_sides=sides,side=max(map(float,sides)) if all(x is not None for x in sides) else None)
def normalize(p):
    p=np.asarray(p,float).copy()
    p[:,:2]-=fixed_vertices(p).min(axis=(0,1))
    return p
def norm(a):
  return np.stack((np.cos(a),np.sin(a)),axis=-1)
class Model:
 def __init__(self,a):
  a=np.asarray(a);n=len(a);i,j=np.triu_indices(n,1);self.n=n;self.i=i;self.j=j;self.a=a;self.P=len(i)
  self.theta=np.column_stack([a[i]+k*np.pi/2 for k in range(4)]+[a[j]+k*np.pi/2 for k in range(4)])
  self.uv=norm(self.theta)
  self.h=.5*(1+abs(np.cos(a[i]-a[j]))+abs(np.sin(a[i]-a[j])))
  self.hw=.5*(abs(np.cos(a))+abs(np.sin(a)))
  self.obj=np.zeros(2*n+1);self.obj[-1]=1.
 def choices(self,xy):
  U=np.einsum('nk,nak->na',xy[self.j]-xy[self.i],self.uv)
  return np.argmax(U,axis=1)
 def matrices(self,B):
  n=self.n;N=2*n;P=self.P;E=self.uv[np.arange(P),B]
  r=np.r_[np.repeat(np.arange(P),4),np.repeat(P+np.arange(N),2)]
  j=np.r_[np.column_stack((2*self.i,2*self.i+1,2*self.j,2*self.j+1)).ravel(),np.column_stack((np.arange(N),np.repeat(N,N))).ravel()]
  v=np.r_[np.column_stack((E,-E)).ravel(),np.tile([1,-1],N)]
  return coo_array((v,(r.astype(np.int32),j.astype(np.int32))),shape=(P+N,N+1)).tocsc(),np.r_[-self.h-PAD,-np.repeat(self.hw+PAD,2)]
 def run(self,B,x=None,trust=None,cap=None,hinge=None):
  A,b=self.matrices(B);lw=np.repeat(self.hw+PAD,2);H=float(cap) if cap is not None else None
  lo=lw.copy();hi=np.repeat(np.inf,2*self.n)
  if trust is not None:
    xx=x[:,:2].ravel();lo=np.maximum(lo,xx-trust);hi=np.minimum(hi,xx+trust)
  if np.any(hi<lo):return None
  E=D=None
  if hinge:
   e,s=hinge;N1=self.uv[e,[B[e],s]]
   E=np.zeros((2,2*self.n+1))
   E[:,2*self.i[e]:2*self.i[e]+2]=-N1;E[:,2*self.j[e]:2*self.j[e]+2]=N1
   D=np.repeat(self.h[e]+PAD,2)
  res=linprog(self.obj,A_ub=A,b_ub=b,A_eq=E,b_eq=D,bounds=[*zip(lo,hi),(0,H)],method='highs',
        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if not res.success:return None
  q=np.column_stack((res.x[:-1].reshape(-1,2),self.a))
  slack=float(np.min(b-A@res.x));eq=float(np.max(abs(E@res.x-D))) if hinge else 0
  if min(slack,-eq)<-2e-9:return None
  return q,float(res.fun),-res.ineqlin.marginals[:self.P],slack,eq
 def neighbor_faces(self,e,b):
  a=self.theta[e]%(2*np.pi);sel=[]
  for j in np.argsort(a,kind='stable'):
   if all(abs((a[j]-a[k]+np.pi)%(2*np.pi)-np.pi)>1e-9 for k in sel):
     sel.append(int(j))
  old=min(sel,key=lambda k:abs((a[k]-a[b]+np.pi)%(2*np.pi)-np.pi));p=sel.index(old)
  return [sel[(p+v)%len(sel)] for v in [-1,1]]
 def intersection(self,e,b,j):
  A=self.uv[e,[b,j]];q=np.linalg.solve(A,np.repeat(self.h[e],2))
  assert np.max(self.uv[e]@q)<=self.h[e]+1e-10
  return q
 def options(self,p,B,Z,r=.38,near=.018):
  d=p[self.j,:2]-p[self.i,:2];scores=np.einsum('nk,nk->n',d,self.uv[np.arange(self.P),B])-self.h
  pool=[]
  for e in np.flatnonzero((scores<=near)|(Z>1e-8)):
   for s in self.neighbor_faces(e,B[e]):
    h=self.intersection(e,B[e],s);move=h-d[e]
    # Both centers move, so a coordinate-wise difference >2r cannot be reached in the trust box.
    pool.append(dict(e=int(e),s=int(s),i=int(self.i[e]),j=int(self.j[e]),old=int(B[e]),stress=float(Z[e]),
       required_pair_delta_inf=float(max(abs(move))),pair_trigger=h.tolist()))
  return pool
def fixed_and_gates(p,L0,capdelta,trust,limit=20):
 p=normalize(p);M=Model(p[:,2]);B=M.choices(p[:,:2])
 ref=M.run(B);assert ref is not None
 x,_,dual,*_=ref
 C=share(x);assert C['side'] is not None
 pool=M.options(x,B,dual,trust)
 pos=sorted([z for z in pool if z['stress']>1e-8],key=lambda q:(q['required_pair_delta_inf']>2*trust,-q['stress'],q['required_pair_delta_inf']))
 other=[z for z in pool if z['stress']<=1e-8]
 # Match each chosen stressed gate against a nonstressed gate with near-identical required motion.
 pool0={}
 for q in pos[:limit]:
   if other:
    k=min(range(len(other)),key=lambda i:abs(other[i]['required_pair_delta_inf']-q['required_pair_delta_inf']))
    pool0[(q['e'],q['s'])]=other.pop(k)
 pos=pos[:limit];queue=[('dual',q)for q in pos]+[('matched',q)for q in pool0.values()]
 out=[];gates=[]
 for tag,t in queue:
  e,s=t['e'],t['s'];u=t|dict(arm=tag)
  if t['required_pair_delta_inf']>2*trust+1e-7:
   out.append(u|dict(blocked='relative displacement exceeds both trust windows'));continue
  q=M.run(B,x,trust,L0+capdelta,(e,s))
  if q is None:
   out.append(u|dict(blocked='guarded hinge LP infeasible or missed numeric guards'));continue
  p0,Lg,d0,sl,eq=q
  alt=B.copy();alt[e]=s
  p1=M.run(alt,p0,trust,L0+capdelta)
  C0=share(p0);assert C0['side'] is not None
  Cd=share(p1[0]) if p1 else None
  out.append(u|dict(gate=C0,guarded_path_lp_slack=sl,hinge_equation_error=eq,face_fixed_endpoint=Cd))
  if p1 is not None:
    gates.append(dict(tag=tag,gate=p0,switched=alt,record=t,endpoint=p1[0],value=Cd['side']))
 return M,B,x,C,out,gates,dict(positive_pairs=len(set(q['e']for q in pool if q['stress']>1e-8)),positive_neighbor_hinges=len([q for q in pool if q['stress']>1e-8]), trust=trust,cap=L0+capdelta)
def refine(M,B,g,p0,L,window):
 # Change bearings on either member of a legally reached gate. Each new full pose independently certifies.
 e=g['record']['e'];i,j=M.i[e],M.j[e];new=g['switched'];g0=g['gate'];R=[]
 for u,v in [(s,0.)for s in [-.025,-.008,.008,.025]]+[(0.,s) for s in [-.025,-.008,.008,.025]]+[(s,-s) for s in [-.04,-.015,.015,.04]]:
  a=M.a.copy();a[i]+=u;a[j]+=v
  x=Model(a).run(new,g0,window,L+.07)
  if x:
   C=share(x[0]);R.append(dict(angle_change=[u,v],**C))
 return R
def second(M,g,L,limit):
 p=g['endpoint'];B=g['switched'];b=M.run(B,p,.30,L+.08);assert b is not None
 X,_,D,*_=b
 opts=[t for t in M.options(X,B,D) if t['stress']>1e-8 and t['e']!=g['record']['e'] and t['required_pair_delta_inf']<.40]
 out=[]
 for t in sorted(opts,key=lambda x:(-x['stress'],x['required_pair_delta_inf']))[:limit]:
  e,s=t['e'],t['s'];hinge=M.run(B,X,.24,L+.065,(e,s))
  if hinge is None:continue
  alt=B.copy();alt[e]=s
  end=M.run(alt,hinge[0],.25,L+.065)
  if end is None:continue
  c0=share(hinge[0]);c1=share(end[0]);assert c0['side'] is not None
  out.append(dict(first=g['record']['e'],second=t,hinge=c0,endpoint=c1,guarded_slack=hinge[3]))
 return out
def controls():
 eps=2e-7
 P=np.array([[.5+eps,.5+eps,0.],[1.5+2*eps,.5+eps,0.],[2.5+3*eps,.5+eps,0.]])
 M=Model(P[:,2]);B=M.choices(P[:,:2]);q=M.run(B);e=0;s=1
 h=M.run(B,q[0],1.3,3.01,(e,s));assert h
 z=B.copy();z[e]=s;x=M.run(z,h[0],1.3,3.01);assert x
 a,b,c=map(share,[q[0],h[0],x[0]])
 assert 3<=a['side']<3.00001 and 2<=c['side']<2.00001
 assert min(h[3],-h[4])>-2e-9 and b['side'] is not None
 # Nonparallel rotated exclusion planes also reconcile at a true Minkowski vertex.
 V=Model(np.array([.15,.62]));b0=V.neighbor_faces(0,0)[0];dw=V.intersection(0,0,b0);assert min(V.h[0]-V.uv[0]@dw)>-1e-10
 return dict(analytical_row=a,hinge=b,after_face_switch=c,nonparallel_rotation_vertex=dw.tolist())
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));a.add_argument('--ns',default='65,71');z=a.parse_args();d=z.baseline
 assert hashlib.sha256(d.read_bytes()).hexdigest()==PIN;D=dict(groups(d));out=dict(control=controls(),tests=[])
 def save():z.out.write_text(json.dumps(out,indent=2))
 for n in map(int,z.ns.split(',')):
  r=verify((n,D[n]));L=float(r[2]);p=np.asarray(D[n],float)
  M,B,x,C,Q,H,shape=fixed_and_gates(p,L,.08,.23,22)
  R=dict(n=n,reference=L,target=L-1e-5,baseline_branch=C,stats=shape,attempts=Q,angle_refits=[],paired_hinges=[])
  out['tests'].append(R);save()
  for tag in ('dual','matched'):
   V=sorted([v for v in H if v['tag']==tag and v['value'] is not None],key=lambda x:x['value'])[:5]
   for g in V:
    W=refine(M,B,g,x,L,.32)
    R['angle_refits'].append(dict(arm=tag,edge=g['record']['e'],branches=W));save()
   for g in V[:2]:
    W=second(M,g,L,6);R['paired_hinges'].append(dict(arm=tag,first=g['record']['e'],variants=W));save()
  print(n,L,shape,[(tag,sum(1 for g in H if g['tag']==tag),min([v['value'] for v in H if v['tag']==tag and v['value'] is not None] or [None])) for tag in ('dual','matched')],flush=True)
if __name__=='__main__':main()
