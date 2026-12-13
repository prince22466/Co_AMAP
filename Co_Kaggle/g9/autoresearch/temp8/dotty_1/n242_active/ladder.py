"""One exact-acceptance active-set ladder from the physically unlocked n242."""
import argparse, csv, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact,wrap
from autoresearch.temp8.dotty_1.n92_collective.collective import center,contact,shear
from autoresearch.temp8.dotty_1.n242_active.active import alt,fit,repair,N,GOAL
PHASE=(.008,.014,.024,.009,.029,.018,.006,.035,.012,.021,.010,.030,.016,.027)
STALE=6
def flat_depth(P):
 t=abs(wrap(P[:,2]));h=.5*(np.cos(t)-np.sin(t));R=[]
 for a in range(2):
  x=P[:,a];q=np.r_[x-h,x+h]
  R.append(int(np.max(np.sum((x-h<=q[:,None]+2e-10)&(x+h>=q[:,None]-2e-10),axis=1))))
 return R
def participation(P,Q):
 a=P[:241,:2];b=Q[:241,:2];am=a.mean(0);bm=b.mean(0)
 U,s,V=np.linalg.svd((a-am).T@(b-bm));J=U@V
 if np.linalg.det(J)<0:U[:,-1]*=-1;J=U@V
 d=np.linalg.norm((a-am)@J+bm-b,axis=1)
 return dict(old_labels_move_006=int(np.count_nonzero(d>.006)),old_labels_move_05=int(np.count_nonzero(d>.05)),internal_rms=float(np.mean(d*d)**.5))
def one(X):
 P,L,i,delta,mode=X
 start=contact(P)
 schedule=(max(GOAL,L-delta*.45),max(GOAL,L-delta),GOAL)
 q=P.copy();S=[];results=[]
 for j,(W,idx)in enumerate(zip(schedule,(1,2,5),strict=True)):
  C=alt(q,P,i+61,j+1)
  q,r=fit(q,W,idx,C,mode)
  e=contact(q)
  r.update(W=W,depth=flat_depth(q),new_contact_edges=len(e-start),lost_contact_edges=len(start-e))
  z=repair(q)
  if z is not None:
   V,Q,way=z
   r.update(draft_repaired_side=V,repair=way,repaired_depth=flat_depth(Q))
   results.append((V,Q,r))
  S.append(r)
 chosen=[]
 physically_topo=[v for v in results if max(v[2]['repaired_depth'])<16]
 for name,C in [('width',results),('unlocked',physically_topo)]:
  if not C:continue
  t=min(C,key=lambda r:r[0])
  if any(np.array_equal(v[1][1],t[1])for v in chosen):continue
  chosen.append((name,t))
 return dict(arm=('active'if mode else 'control'),trace=S),chosen
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
 D.mkdir(parents=True,exist_ok=True)
 spec=dict(N=N,phase=PHASE,stale=STALE,accepted_only_if_exact_narrower_by=.0001,accept_core_max_depth=15,
    arms='same exact physically unlocked parent and equal release budgets',cores=2,stop_if_exact_sub16=True)
 (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
 [(n,raw)]=list(groups(z.seed));assert n==N
 diag=routes(n,raw);assert all(p['side']for p in diag.values())
 P=center(np.asarray(raw,float));L=max(float(p['side'])for p in diag.values());assert max(flat_depth(P))<16
 ref=P.copy();sha=hashlib.sha256(z.seed.read_bytes()).hexdigest()
 shear.native(D)
 d=dict(spec=spec,source=diag,source_sha256=sha,rounds=[],accepted=[])
 j=0
 with ProcessPoolExecutor(max_workers=2)as pool:
  for i,s in enumerate(PHASE):
   R=[];valid=[];start=L
   for r,Z in pool.map(one,[(P,L,i,s,k)for k in (0,1)]):
    A=[]
    for name,(w,q,b) in Z:
     v=exact(q,w,D,f'cycle{i}_{r["arm"]}_{name}')
     c=dict(selection=name,witness=v,depth=b['repaired_depth'],motion=participation(ref,q))
     A.append(c)
     if v['side'] is not None and v['side']<L-.0001 and max(c['depth'])<16:valid.append((v['side'],q,c,r['arm']))
    R.append(r|{'saved':A})
   info=dict(cycle=i,start=start,arms=R)
   if valid:
    L,q,c,which=min(valid,key=lambda q:q[0]);P=center(q)
    accept=dict(cycle=i,chosen_arm=which,side=L,witness=c['witness'],depth=c['depth'],motion=c['motion'])
    d['accepted'].append(accept);info['accept']=accept;j=0
   else:j+=1
   d['rounds'].append(info);d['current_side']=L
   (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
   if L<16. or j>=STALE:break
 print('accepted',[(a['cycle'],a['chosen_arm'],a['side'])for a in d['accepted']], 'end',d['current_side'],flush=True)
if __name__=='__main__':main()
