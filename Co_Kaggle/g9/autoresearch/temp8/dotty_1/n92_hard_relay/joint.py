"""Mover-compatible relay endpoint bank, enforcing the five old core deletions."""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap,gaps
from autoresearch.temp8.dotty_1.n92_hard_relay import relay as T
from autoresearch.temp8.dotty_1.n92_collective.collective import center,shear
SUPPORT=(80,76,23,64,62,60,52,19,24,71,79,6)
COREMAP=(2,3,0,4,1)
def corehalf(t):
 a=abs(wrap(t));return .5*(np.cos(a)-np.sin(a))
def exact_clique(B,report):
 # Every interclass comparison with strict positive physical penetration
 # is a genuine conflict. Do not retain the greedy beam as a proof.
 MS={}
 c=[]
 from autoresearch.temp8.dotty_1.n92_hard_relay.audit import poly
 for j,(A,v) in enumerate(B):
  for k,(D,w) in enumerate(B):
   if j>=k:continue
   Q=D[None,:,:2]-A[:,None,:2]
   u,v=np.cos(A[:,2])[:,None],np.sin(A[:,2])[:,None];x,y=np.cos(D[:,2])[None,:],np.sin(D[:,2])[None,:]
   U=np.maximum(abs(Q[:,:,0]*u+Q[:,:,1]*v),abs(Q[:,:,1]*u-Q[:,:,0]*v))
   V=np.maximum(abs(Q[:,:,0]*x+Q[:,:,1]*y),abs(Q[:,:,1]*x-Q[:,:,0]*y))
   h=.5*(1+abs(np.sin(A[:,2,None]-D[None,:,2]))+abs(np.cos(A[:,2,None]-D[None,:,2])))
   ok=np.maximum(U,V)>=h-2e-8
   MS[j,k]=[sum(1<<int(i)for i in np.flatnonzero(row))for row in ok]
   MS[k,j]=[sum(1<<int(i)for i in np.flatnonzero(row))for row in ok.T]
   c.append(dict(pair=[T.MOVERS[j],T.MOVERS[k]],guarded_compatible=int(ok.sum())))
 count=0
 def dfs(opts,J):
  nonlocal count
  count+=1
  if count>300000:return None
  if not opts:return J
  k=min(opts,key=lambda x:opts[x].bit_count())
  V=opts[k]
  while V:
   z=V&-V;i=z.bit_length()-1;V-=z
   d={a:y&MS[k,a][i]for a,y in opts.items()if a!=k}
   if all(d.values()):
    r=dfs(d,J|{k:i})
    if r is not None:return r
  return None
 z=dfs({i:(1<<len(x[0]))-1 for i,x in enumerate(B)},{})
 report.append(dict(guarded_pair_counts=c,visited=count,guarded_branch_closed=count<=300000 and z is None,
                    alternative_5way_compatible=z is not None))
 if z is None:return None,report
 return np.array([B[i][0][z[i]]for i in range(len(B))]),report
def catalog(P):
 held=P[np.setdiff1d(np.arange(len(P)),(*T.MOVERS,*SUPPORT))]
 centers=np.stack(np.meshgrid(np.arange(-1.22,1.221,.055),np.arange(-.50,.501,.055)),axis=-1).reshape((-1,2))
 B=[];reported=[]
 for idx,i in enumerate(T.MOVERS):
  phi=np.r_[P[i,2],np.linspace(-np.pi/4,np.pi/4,18,endpoint=False)]
  t=np.tile(phi,len(centers));X=np.repeat(centers,len(phi),axis=0)+P[i,:2]
  h=.5*(abs(np.cos(t))+abs(np.sin(t)))
  wall=np.max(abs(X),axis=1)+h<10./2-2e-6
  J=np.array([k for k in T.CORE[COREMAP[idx]] if k not in T.MOVERS])
  s=corehalf(P[J,2]);u=max(P[J,0]-s);v=min(P[J,0]+s)
  b=corehalf(t);cut=(X[:,0]+b<u-.01)|(X[:,0]-b>v+.01)
  motion=np.linalg.norm(X-P[i,:2],axis=1)
  mask=wall&cut&(motion>.04)
  if i==70:mask&=X[:,0]>P[i,0]+.25
  if i in (45,67,72):mask&=X[:,0]<P[i,0]-.06
  X=X[mask];t=t[mask]
  if not len(X):return None,reported
  score=T.candidate_cost(held,X,t,9.99995)+.002*motion[mask]**2
  ix=np.argsort(score,kind='stable')
  sel=[];seen=set()
  for j in ix:
   key=tuple(np.rint([X[j,0]/.07,X[j,1]/.07,t[j]/.16]).astype(int))
   if key in seen:continue
   seen.add(key);sel.append(j)
   if len(sel)>=140:break
  A=np.c_[X[sel],t[sel]]
  B.append((A,score[sel]))
  reported.append(dict(label=i,initial_full_slots=len(X),deduplicated_slots=len(A),best_cost=float(score[ix[0]])))
 # Build a simultaneous, pairwise exact geometric assignment; choose no
 # overlapping pair of mover endpoints. Different from unilateral slots.
 active=[(0.,np.empty((0,3)),[])]
 for idx in (3,0,4,2,1):
  A,c=B[idx]
  alternatives=[]
  for weight,old,ids in active:
   if len(old):
    Delta=A[:,None,:2]-old[None,:,:2]
    u,v=np.cos(A[:,2])[:,None],np.sin(A[:,2])[:,None]
    x,y=np.cos(old[:,2])[None,:],np.sin(old[:,2])[None,:]
    U=np.maximum(abs(Delta[:,:,0]*u+Delta[:,:,1]*v),abs(Delta[:,:,1]*u-Delta[:,:,0]*v))
    V=np.maximum(abs(Delta[:,:,0]*x+Delta[:,:,1]*y),abs(Delta[:,:,1]*x-Delta[:,:,0]*y))
    h=.5*(1+abs(np.sin(A[:,2,None]-old[None,:,2]))+abs(np.cos(A[:,2,None]-old[None,:,2])))
    ok=np.all(np.maximum(U,V)>=h+1e-8,axis=1)
   else:ok=np.ones(len(A),dtype=bool)
   for z in np.flatnonzero(ok)[:28]:
    alternatives.append((weight+c[z],np.r_[old,A[z:z+1]],[*ids,idx]))
  active=sorted(alternatives,key=lambda a:a[0])[:96]
  if not active:return exact_clique(B,reported)
 _,q,idx=active[0];U=np.asarray(q)[np.argsort(idx)]
 return U,reported
def worker(a):
 P,Q,k=a
 T.CARRIERS=SUPPORT
 T.phase_plan=lambda P,j:Q.copy()
 return T.job((P,0,k))
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('source_root',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
 D.mkdir(parents=True,exist_ok=True)
 src=z.source_root/T.SRC;assert hashlib.sha256(src.read_bytes()).hexdigest()==T.SHA
 [(n,s)]=list(groups(src));p=center(np.asarray(s,float));u,diag=catalog(p)
 out=dict(source_sha=T.SHA,supplied_support=SUPPORT,movers=T.MOVERS,per_mover_catalog=diag,results=[])
 if u is not None:
  out['simultaneous_compatible_primary_waypoints']=u.tolist()
  out['actual_displacements']=(u-p[list(T.MOVERS)]).tolist()
  out['waypoint_mutual_peak_overlap']=max(np.maximum(gaps(u)[1],0.),default=0.)
  shear.native(D)
  with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(worker,[(p,u,k)for k in (0,1)]))
  for r,A in R:
   W=[]
   for name,(rec,Q,L)in A:
    c=exact(Q,L,D,f'{r["arm"]}_{name}')
    W.append(dict(selection=name,stage=rec['stage'],witness=c,tenfold_core_depth=T.depth(Q),old_core_widths=T.cut_metric(Q),full_peaks=[T.peak(Q,a)['explicit_polygon_load']for a in (0,1)]))
   out['results'].append(r|{'saved':W})
 (D/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')
 print([(a['arm'],[(b['witness']['side'],b['tenfold_core_depth'],b['full_peaks'])for b in a['saved']])for a in out['results']])
if __name__=='__main__':main()
