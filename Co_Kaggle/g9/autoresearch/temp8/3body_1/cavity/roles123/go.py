import os,sys,math,gzip,json,warnings,hashlib
from pathlib import Path
import numpy as np
from itertools import product
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from decimal import Decimal as DD
from frame import rot,exactish,rigid_lower
from transfer_patch import serialize,verify,group
from transfer import read,length
from cavity import half
from choose import align
PAD=3e-7
def faces(p):
 h=half(p[:,2,None]);return np.c_[p[:,:2]-h,-p[:,:2]-h]
def assign(p,a,wa):
 q=align(rot(p,a));ini=faces(p);ini-=ini.min(0);g=faces(q);g-=g.min(0);whole=[]
 for w in wa:
  old=np.flatnonzero(ini[:,w]<1e-6);ca=np.flatnonzero((ini[:,w]>.0001)&(g[:,w]<1.4));us=[]
  for i in ca:
   s=q[i].copy();ax=w%2;sgn=1 if w>=2 else -1;s[ax]+=sgn*g[i,w];k=np.arange(len(p))!=i;d=s[:2]-q[k,:2];f=q[k,2];t=np.c_[f,f+np.pi/2,np.full(len(f),s[2]),np.full(len(f),s[2]+np.pi/2)];gap=(abs(d[:,0,None]*np.cos(t)+d[:,1,None]*np.sin(t))-half(t-f[:,None])-half(t-s[2])).max(1);oc=np.maximum(0,-gap)
   us.append((float(g[i,w]+.75*oc.sum()+.35*oc.max()),int(i),int(w)))
  whole.append(us)
 opts=[]
 for x,y in product(*whole):
  if x[1]==y[1] or np.linalg.norm(q[x[1],:2]-q[y[1],:2])<2.8:continue
  opts.append((x[0]+y[0],[x[1],y[1]]))
 return sorted(opts)
def patch(p,roles,wa,theta,transfer=True,control=False,full=False):
 n=len(p);orig=faces(p);orig-=orig.min(0);q=align(rot(p,theta));h=half(q[:,2,None]);lim=length(q);q[:,:2]+=.00001
 old=[np.flatnonzero(orig[:,w]<1e-7) for w in wa]
 # Exchange bearing classes at one new wall site and a distant source site. Distinct from a permutation of labels.
 chosen=set(roles);other=None
 if transfer:
  i=roles[0];op=np.abs(np.sin(2*(p[:,2]-p[i,2])))>.3;d=np.linalg.norm(q[:,:2]-q[i,:2],axis=1);eligible=np.flatnonzero(op&(d>3.)&(d<10))
  if len(eligible):
   j=int(eligible[np.argmin(d[eligible])]);q[i,2],q[j,2]=q[j,2],q[i,2];chosen.add(j);other=j
 # Seed new bearing-class contacts by projection of carriers to walls and mild neighborhood dragging.
 v=q.copy();fg=faces(v);fg-=fg.min(0);delta=np.zeros_like(q[:,:2])
 for k,w in zip(roles,wa):
  j=w%2;s=(-1 if w<2 else 1);shift=s*fg[k,w];dis=np.linalg.norm(q[:,:2]-q[k,:2],axis=1);delta[:,j]+=shift*np.exp(-dis**2/(2*.76**2));delta[k,j]=shift
 v[:,:2]+=delta
 R=np.array([.56 if i not in chosen else 1.55 for i in range(n)]);R[:]=8 if full else R
 pos=q[:,:2];h=half(q[:,2]);lo=np.maximum(h[:,None]+PAD,pos-R[:,None]);hi=pos+R[:,None];
 if full:lo[:]=h[:,None]+PAD;hi[:]=7
 dim=2*n+1;W=2*n;lb=[*lo.ravel(),0.];ub=[*hi.ravel(),max(6.,lim+1.8)];rows=[];cols=[];vals=[];bot=[];top=[];ig=[0]*dim
 def add(ix,y,l=-np.inf,u=np.inf):
  rows.extend([len(bot)]*len(ix));cols.extend(ix);vals.extend(y);bot.append(l);top.append(u)
 for i in range(n):
  for j in [0,1]:add([2*i+j,W],[1.,-1.],u=-h[i]-PAD)
 for ii,w,oldids in zip(roles,wa,old):
  j=w%2
  for k in oldids:
   if k==ii:continue
   if w<2:lb[2*k+j]=max(lb[2*k+j],h[k]+.018)
   else:add([2*k+j,W],[1.,-1.],u=-h[k]-.018)
  if w<2:ub[2*ii+j]=h[ii]+PAD+2e-8
  else:add([2*ii+j,W],[1.,-1.],l=-h[ii]-PAD-2e-8)
 if any(l>u for l,u in zip(lb,ub)):return None,dict(status='wall_bounds_empty')
 pairs=[];N=np.arange(n);near={i for i in N if min(np.linalg.norm(pos[i]-pos[k]) for k in chosen)<1.9}
 for i in range(n):
  for j in range(i):
   if np.linalg.norm(np.maximum(0.,np.maximum(lo[i]-hi[j],lo[j]-hi[i])))>1.415:continue
   ang=np.r_[q[i,2]+np.arange(4)*np.pi/2,q[j,2]+np.arange(4)*np.pi/2];U=np.unique(np.round(np.c_[np.cos(ang),np.sin(ang)],13),axis=0);aa=np.arctan2(U[:,1],U[:,0]);H=half(aa-q[i,2])+half(aa-q[j,2])+PAD;dl=lo[i]-hi[j];du=hi[i]-lo[j];minv=np.where(U>=0,U*dl,U*du).sum(1);maxv=np.where(U>=0,U*du,U*dl).sum(1)
   if (minv>=H+1e-8).any():continue
   can=np.flatnonzero(maxv>=H-1e-9);m=U@(v[i,:2]-v[j,:2])-H;ids=can[np.argsort(-m[can])];
   if not len(ids):return None,dict(status='pair_no_direction')
   if (i not in near and j not in near) or len(ids)<2:cost=1e6
   else:cost=float(m[ids[0]]-m[ids[1]]+.06*max(0,m[ids[0]])-.45*(i in chosen or j in chosen))
   pairs.append((cost,i,j,ids,U,H,minv))
 pairs.sort(key=lambda t:t[0]);switched=0;dynamic=0
 for zz,(cost,i,j,opts,U,H,minv) in enumerate(pairs):
  op=opts if full or (zz<22 and cost<1e5) else opts[:1];vv=[]
  for o in op:
   x,y=U[o];idx=[2*i,2*i+1,2*j,2*j+1];vvv=[x,y,-x,-y];hh=H[o]
   if len(op)>1:
    k=len(lb);lb.append(0);ub.append(1);ig.append(1);M=max(1e-9,hh-minv[o]+1e-8);idx.append(k);vvv.append(-M);hh-=M;vv.append(k)
   add(idx,vvv,l=hh)
  if vv:add(vv,[1.]*len(vv),1.,1.);dynamic+=1
 B=coo_matrix((vals,(rows,cols)),shape=(len(bot),len(lb))).tocsc();c=np.zeros(len(lb));c[W]=1
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=milp(c,integrality=ig,bounds=Bounds(lb,ub),constraints=LinearConstraint(B,bot,top),options={'threads':1,'time_limit':2.8,'mip_rel_gap':0.,'mip_feasibility_tolerance':1e-9})
 rec=dict(status=int(res.status),message=res.message,n_binary=int(sum(ig)),disjunctive_pairs=dynamic,donated_bearing_from=other,wall_ids=roles,walls=wa,frame_deg=np.rad2deg(theta),bound=res.mip_dual_bound if getattr(res,'mip_dual_bound',None) is not None else None)
 if res.x is None:return None,rec
 out=np.c_[res.x[:2*n].reshape(-1,2),q[:,2]];rec['side']=length(out);return out,rec
def v20(q):
 b=serialize(q);ck=verify(b,len(q));assert all(t['reason']=='ok' for t in ck.values()),ck;return b,ck
def plan(src,out):
 p=align(read(src,[123])[123]);inc=length(p);b=group(src,123);rig,dom=exactish(p);lb=rigid_lower(b);orig=faces(p);orig-=orig.min(0)
 # 3 nonzero frame positions chosen from nearest resolvable hull support event plus bisector.
 evt=sorted(set([round(d%(np.pi/2),12) for l,r,k in dom for d in [l,r]]));ev=[(a if a<np.pi/4 else a-np.pi/2) for a in evt];left=max(x for x in ev if x<-.0001);right=min(x for x in ev if x>.0001);thetas=[0.,left/2,right/2,left,right]
 jobs=[];rng=np.random.default_rng(116123)
 for a in thetas:
  for wa in [[2,3],[0,2],[1,3]]:
   choices=assign(p,a,wa)
   if len(choices)<2:continue
   t=choices[0];d=choices[1+int(rng.integers(min(7,len(choices)-1)))];jobs.append(dict(frame=a,walls=wa,candidate_pairs=len(choices),guided=t,decoy=d))
 z=dict(n=123,incumbent=verify(b,123),strict=inc-.0001,rigid_event_min=rig,rigid_lower=lb,frame_domains=dom,body_supporters=[np.flatnonzero(orig[:,w]<1e-7).tolist() for w in range(4)],jobs=jobs)
 (out/'plan.json').write_text(json.dumps(z,indent=2));print(rig,lb['lower'],len(jobs))
def work(src,out,m):
 p=align(read(src,[123])[123]);z=json.loads((out/'plan.json').read_text());rr=[];best=None
 for i,j in enumerate(z['jobs']):
  sc,ids=j[['decoy','guided'][m]];q,r=patch(p,ids,j['walls'],j['frame']);r['job']=i;r['assignment_cost']=sc
  if q is not None:
   try:b,c=v20(q)
   except AssertionError:c=None
   if c:
    r['v20']=c
    if best is None or length(q)<best[0]:best=length(q),i;(out/f'best_{m}.csv').write_bytes(b)
  rr.append(r);(out/f'arm_{m}.json').write_text(json.dumps(dict(best=best,rows=rr),indent=2))
def check(src,out):
 p=align(read(src,[123])[123]);ck=[];z=json.loads((out/'plan.json').read_text());inc=float(z['incumbent']['decimal']['side'])
 for m in [0,1]:
  arm=json.loads((out/f'arm_{m}.json').read_text());rr=arm['rows'];summ=dict(arm=m,total=len(rr),legal=sum('v20' in r for r in rr),infeasible=sum(r['status']==2 for r in rr),limited=sum(r['status']==1 for r in rr))
  if arm['best']:
   side,i=arm['best'];r=rr[i];name=f'best_{m}.csv';q=read(out/name,[123])[123];b=(out/name).read_bytes();v=verify(b,len(q));f=faces(q);f-=f.min(0);old=z['body_supporters'];changes=[]
   for w,k in zip(r['walls'],r['wall_ids']):
    changes.append(dict(wall=w,new=k,new_gap=float(f[k,w]),old_min_remaining_clearance=float(min(f[old[w],w]))));assert f[k,w]<1e-6
   summ.update(best=side,vs_S13=side-inc,job=i,role_change=changes,v20=v,hash=hashlib.sha256(b).hexdigest())
  ck.append(summ)
 (out/'checks.json').write_text(json.dumps(ck,indent=2));print(ck)
if __name__=='__main__':
 src,out=map(Path,sys.argv[1:3]);mode=sys.argv[3]
 if mode=='prep':plan(src,out)
 elif mode=='check':check(src,out)
 else:work(src,out,int(mode))
