"""Frame-growth differential. Old/new IDs inferred only after rigid + injective registration."""
from pathlib import Path
import numpy as np,sys,json,math,hashlib
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from transfer import read,length
from choose import align
from cavity import half
from refit import separating_axes
from capture import desc,binang,fold
P=np.pi
def trans(q,k):
 p=q.copy();x,y,a=q.T
 if k>=4:p[:,0]=-x;p[:,2]=-a
 for _ in range(k%4):p[:,:2]=p[:,[1,0]]*[-1.,1.];p[:,2]+=P/2
 return align(p)
def key(q,o,new,walls,H):
 # Local inside normal from nearest one of the two proposed growth walls. Sign of
 # tangential direction is canonicalized by the grain bearing, so the two walls
 # and mirror-related rows have the same schema.
 x=q[new,:2];dist=np.where(walls,H-x,x);ax=int(np.argmin(dist));u=np.eye(2)[ax]*(1 if walls[ax] else -1);t=np.array([-u[1],u[0]]);d=q[new,:2]-q[o,:2];dx=d@u;dy=d@t;dirn=np.arctan2(u[1],u[0])
 ao=fold(int(binang(q[o,2]-dirn)));an=fold(int(binang(q[new,2]-dirn)))
 def tag(v):return 'A' if abs(v)<=1 else ('D' if abs(v)>=11 else 'O')
 if tag(ao)==tag(an)=='A':return None
 canonical=1 if (ao if tag(ao)!='A' else an)>=0 else -1
 shear='straight' if abs(dy)<.28 else ('forward' if dy*canonical>0 else 'backward')
 depth='in' if dx>.62 else ('side' if dx>-.1 else 'out')
 # Include whether material bearings actually differ; tiny folds count as same.
 aa='co' if abs(fold(ao-an))<=1 else 'mixed'
 return '/'.join([tag(an),tag(ao),aa,depth,shear])
def graph(p):
 i,j=cKDTree(p[:,:2]).query_pairs(1.70,output_type='ndarray').T;u,h=separating_axes(p,i,j);g=((p[i,:2]-p[j,:2])*u).sum(1)-h
 return set(map(tuple,np.c_[i[g<.012],j[g<.012]].tolist())),np.c_[i,j],g
def mapped(old,new):
 q=align(new);L=length(q);l=length(old);D=L-l;tree=cKDTree(q[:,:2]);bases=[trans(old,k) for k in range(8)];scores=[]
 for k,p in enumerate(bases):
  for ix in [0,1]:
   for iy in [0,1]:
    off=np.array([ix,iy])*D;A=p[:,:2]+off
    dv,idx=tree.query(A);da=(q[idx,2]-p[:,2]+P/4)%(P/2)-P/4
    scores.append((np.mean(dv*dv+.16*da*da),k,ix,iy))
 best=None
 for _,k,x,y in sorted(scores)[:6]:
  p=bases[k].copy();off=np.array([x,y])*D;p[:,:2]+=off
  # Only global translations, not deformation, are used to establish identities.
  for _ in range(2):
   ds=cdist(p[:,:2],q[:,:2]);ang=(p[:,2,None]-q[None,:,2]+P/4)%(P/2)-P/4;c=ds*ds+.16*ang*ang;ii,jj=linear_sum_assignment(c)
   if _==0:p[:,:2]+=np.clip(np.median(q[jj,:2]-p[:,:2],axis=0),-.16,.16)
  sc=float(np.mean(c[ii,jj]));diff=ds[ii,jj] # no raw coordinates exported
  if best is None or sc<best[0]:best=(sc,p,jj,diff,np.array([not x,not y]),[k,x,y],ds)
 return q,L,best
def analyze(old,new):
 q,H,(sc,p,jj,d,walls,orient,ds)=mapped(old,new);N=len(q);newset=set(range(N))-set(map(int,jj));mask=np.array([i in newset for i in range(N)]);f=np.where(walls[None,:],H-q[:,:2],q[:,:2]);frame_fraction=float((f[mask].min(1)<1.50).mean())
 prev,_,_=graph(p);now,edges,g=graph(q);inherited=set(tuple(sorted((int(jj[i]),int(jj[j])))) for i,j in prev);oldnow={e for e in now if not mask[e[0]] and not mask[e[1]]};ret=len(oldnow&inherited)/max(1,len(inherited|oldnow));hist={};mixed=[];cross=[];newnew=0
 for (i,j),gg in zip(edges,g):
  if mask[i]==mask[j]:
   if mask[i] and gg<.012:newnew+=1
   continue
  newi,oldi=(int(i),int(j)) if mask[i] else (int(j),int(i));k=key(q,oldi,newi,walls,H)
  if gg<.012:cross.append([newi,oldi])
  if k is None:continue
  z=hist.setdefault(k,[0,0]);z[0]+=1;z[1]+=int(gg<.012)
  if gg<.012:mixed.append([newi,oldi,k])
 unambig=(ds[np.arange(len(p)),jj]+.18<np.sort(np.where(np.arange(len(q))[None,:]==jj[:,None],np.inf,ds),axis=1)[:,0])&(d<.27);tilt=sum((abs(fold(binang(q[mask,2])))>=2).tolist())
 st=dict(n0=len(p),n1=N,registration_D4_side=orient,matched_RMS=float(np.mean(d*d)**.5),known_old_fraction=float(unambig.mean()),old_moved_over_005=int(sum(d>.05)),new_count=len(newset),new_on_two_wall_fraction=frame_fraction,new_tilt_count=int(tilt),inherited_edges=len(inherited),old_common=len(oldnow&inherited),lost_old=len(inherited-oldnow),new_old_old=len(oldnow-inherited),jaccard=ret,old_new_contact=len(cross),new_new_contact=newnew,oblique_old_new=len(mixed),oblique_hist=hist,oblique_examples=mixed,matched_indices=jj.tolist(),new_indices=sorted(newset))
 # Any criterion failure bars a fit. Strong geometric change cannot rescue unreliable matching.
 confident_old=set(int(x) for x in jj[unambig]);st['mixed_with_confident_old_endpoint']=sum(oi in confident_old for _,oi,k in mixed)
 st['conditions']=dict(identities=st['matched_RMS']<=.30 and st['known_old_fraction']>=.83 and ret>=.72 and frame_fraction>=.73,nontrivial=st['old_moved_over_005']>=.05*len(p) or (st['new_tilt_count']>=3 and st['lost_old']+st['new_old_old']>=6),six_cross=len(mixed)>=6)
 return st
def gate(R):
 hist=[r['oblique_hist'] for r in R];share=[k for k in hist[0] if all(k in h and h[k][1]>=2 and h[k][1]/h[k][0]>=.65 for h in hist)];yes=all(all(v for v in r['conditions'].values()) for r in R) and len(share)>=2
 return dict(passed=yes,shared_roles=share)
def fixture(s,ang=None):
 a=0. if ang is None else np.deg2rad(ang);pitch=(1+np.cos(2*a)+np.sin(2*a))/(2*np.cos(a))+1e-6
 return np.array([[.70+i*pitch,.70+j*pitch, a*(1 if (i+j)%2 else -1)] for i in range(s) for j in range(s)])
def panel(s,ang):
 # Alternating row and column shifts create two signed, staggered new-frame roles.
 a=np.deg2rad(ang);hp=(1+np.cos(2*a)+np.sin(2*a))*.5
 dy=.285;pitchX=pitchY=(hp-np.sin(a)*dy)/np.cos(a)+1e-6
 return np.array([[.70+i*pitchX+dy*(j%2),.70+j*pitchY+dy*(i%2),a*(1 if (i+j)%2 else -1)] for i in range(s) for j in range(s)])
def main(src,o):
 o.mkdir(exist_ok=True,parents=True);c=[]
 for nm,angs in [('integer',[None,None,None]),('tilted',[12.,14.,16.])]:
  pp=[fixture(i+7,t) for i,t in enumerate(angs)];R=[analyze(p,q) for p,q in zip(pp,pp[1:])];c.append(dict(name=nm,transitions=R,gate=gate(R)))
 assert not c[0]['gate']['passed'] and all(z['oblique_old_new']>=6 for z in c[1]['transitions'])
 pp=[panel(s,a) for s,a in [(7,16.),(8,18.),(9,20.)]];R=[analyze(p,q) for p,q in zip(pp,pp[1:])];cg=gate(R);assert cg['passed'];print('panel',cg,[(r['conditions'],r['oblique_old_new'],r['known_old_fraction'],r['new_on_two_wall_fraction']) for r in R]);c.append(dict(name='two_staggered_roles',transitions=R,gate=cg))
 from transfer_patch import serialize,verify
 for i,p in enumerate(pp):
  bb=serialize(p);ck=verify(bb,len(p));assert all(t['reason']=='ok' for t in ck.values());(o/f'control_panel_{len(p)}.csv').write_bytes(bb);c[-1].setdefault('poses',[]).append(dict(n=len(p),sha=hashlib.sha256(bb).hexdigest(),v20=ck))
 (o/'controls.json').write_text(json.dumps(c,indent=2))
 cases=[(499,22,22.8268),(632,25,25.6368),(500,22,22.84292),(585,24,24.69789),(582,24,24.6288),(542,23,23.7782)]
 # Deduplicate old-size files but never use a real target geometry in its own gate.
 seen=[];targets=set(n for n,_,_ in cases)
 for n,k,tar in cases:
  a=n-(2*k-1);b=a-(2*k-3);cc=b-(2*k-5);Z=read(src,[cc,b,a]);assert n not in Z
  if len(Z)<3:continue
  rr=[analyze(Z[cc],Z[b]),analyze(Z[b],Z[a])];gg=gate(rr);case=dict(n=n,source=[cc,b,a],target=tar,transitions=rr,**gg);seen.append(case);print(n,[(r['matched_RMS'],r['known_old_fraction'],r['jaccard'],r['new_on_two_wall_fraction'],r['old_moved_over_005'],r['new_tilt_count'],r['oblique_old_new'],r['conditions']) for r in rr],gg,flush=True)
  if gg['passed']:
   (o/'seed_graph.json').write_text(json.dumps(desc(Z[a]),separators=(',',':')));break
 (o/'gates.json').write_text(json.dumps(seen,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
