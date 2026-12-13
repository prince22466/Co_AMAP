"""Interlocking hinged brushtiles; all positions/angles generated from discrete tilings, no donor coordinates."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog
from scipy import sparse
import itertools,json,sys
from refit import checks,refit
from pilot import center
PITCH=1.000001;PAD=2e-6
LOCAL=np.array([[-1.5,-.5],[-.5,-.5],[-.5,.5],[.5,.5]])*PITCH
def h(a):
 return .5*(abs(np.cos(a))+abs(np.sin(a)))
def dh(a):
 # Continuous support is nonsmooth at the tiling axes; use the 0 subgradient there.
 a=(a+np.pi/4)%(np.pi/2)-np.pi/4
 return np.where(abs(a)<1e-10,0.,.5*(-np.sin(a)+np.sign(a)*np.cos(a)))
def param(seed):
 k,x,y,rot,flip=np.array(seed).T; w=np.c_[x,y,rot*np.pi/2,np.zeros(len(k))]
 return k,flip,w
def geom(k,flip,w):
 g=np.repeat(np.arange(len(k)),k);idx=np.concatenate([np.arange(n) for n in k]);c=(idx>=2).astype(float);f=flip[g];a=w[g,2]+c*f*w[g,3];q=LOCAL[idx];ex=np.c_[np.cos(a),np.sin(a)];ey=np.c_[-np.sin(a),np.cos(a)]
 v=q[:,0,None]*ex+q[:,1,None]*ey*f[:,None];p=w[g,:2]+v;aa=(a+np.pi/4)%(np.pi/2)-np.pi/4
 return p,g,aa,np.c_[-v[:,1],v[:,0]],c*f
def overlaps(p,a,i,j):
 ang=np.c_[a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2];U=np.stack((np.cos(ang),np.sin(ang)),2);d=p[j]-p[i];pr=np.einsum('ijk,ik->ij',U,d);win=abs(pr).argmax(1);rr=np.arange(len(i));u=U[rr,win]*np.sign(pr[rr,win])[:,None]
 gap=abs(pr[rr,win])-.5-h(a[i]-a[j]);return gap,u,win,d
def lines(k,f,w):
 p=geom(k,f,w)[0];out=[]
 for dim in [0,1]:
  for key in range(8):
   ii=np.flatnonzero(abs(p[:,dim]-(.5+key))<.01)
   if len(ii)==8:out.append((dim,key,ii))
 return out
def chord(p,a,groups):
 # R is offset from center up to which horizontal (or vertical) chord length >= 1.
 c=np.cos(abs(a));s=np.sin(abs(a));R=(c+s)/2-c*s;dr=(.5*(c-s)-(c*c-s*s))*np.sign(a)
 out=[]
 for d,key,ii in groups:
  i=ii[np.argmin((p[:,d]+R)[ii])];j=ii[np.argmax((p[:,d]-R)[ii])]
  out.append((d,key,i,j,float(p[i,d]+R[i]-p[j,d]+R[j])))
 return out,R,dr
def fit(k,flip,w,L,bound,steps,groups=(),cw=0.):
 p,g,a,_,_=geom(k,flip,w);i,j=np.triu_indices(len(g),1)
 # Bound shifted centers/angles, but no pair excluded by proximity in this soft model.
 v=(g[i]!=g[j]);i,j=i[v],j[v];m=len(k);n=len(g)
 def loss(flat):
  x=flat.reshape(m,4);p,g,a,rot,b=geom(k,flip,x);gap,u,win,d=overlaps(p,a,i,j);bad=np.maximum(PAD-gap,0);weight=-2*bad
  inc=weight[:,None]*u;pg=np.zeros((n,2))
  for col in (0,1):pg[:,col]=np.bincount(j,inc[:,col],minlength=n)-np.bincount(i,inc[:,col],minlength=n)
  ag=np.bincount(np.where(win<2,i,j),weight*(-u[:,1]*d[:,0]+u[:,0]*d[:,1]),minlength=n)
  inc=weight*dh(a[i]-a[j]);ag+=np.bincount(j,inc,minlength=n)-np.bincount(i,inc,minlength=n)
  ext=h(a)[:,None];lo=np.maximum(0,ext+PAD-p);hi=np.maximum(0,p+ext+PAD-L);pg+=2*(hi-lo)
  ex=0.
  if cw:
   info,_,dr=chord(p,a,groups)
   for dd,_,ii,jj,ov in info:
    z=max(0.,ov+.012);v=2*cw*z;ex+=cw*z*z;pg[ii,dd]+=v;pg[jj,dd]-=v;ag[ii]+=v*dr[ii];ag[jj]+=v*dr[jj]
  ag+=2*np.sum(lo+hi,1)*dh(a)+np.sum(pg*rot,1)
  grad=np.stack([np.bincount(g,z,minlength=m) for z in [pg[:,0],pg[:,1],ag,ag*b]],1)
  return ex+bad@bad+np.sum(lo**2+hi**2),grad.ravel()
 r=minimize(loss,w.ravel(),jac=True,method='L-BFGS-B',bounds=bound,options={'maxiter':steps,'gtol':3e-8,'ftol':1e-13,'maxls':16})
 return r.x.reshape(m,4),{'f':float(r.fun),'it':int(r.nit)}
def hard(k,f,w):
 p,g,a,_,_=geom(k,f,w);n=len(g);m=len(k);off=p-w[g,:2];rows=[];rhs=[]
 def put(js,vs,b):rows.append((js,vs));rhs.append(b)
 for i in range(n):
  for z in (0,1):
   put([2*g[i]+z],[-1.],off[i,z]-h(a[i])-PAD);put([2*g[i]+z,2*m],[1.,-1.],-off[i,z]-h(a[i])-PAD)
 i,j=np.triu_indices(n,1);v=g[i]!=g[j];i,j=i[v],j[v];gg,U,win,d=overlaps(p,a,i,j)
 for ii,jj,u in zip(i,j,U):
  put([2*g[ii],2*g[ii]+1,2*g[jj],2*g[jj]+1],list(np.r_[u,-u]),float(u@(off[jj]-off[ii]))-.5-h(a[ii]-a[jj])-PAD)
 V=[];I=[];J=[]
 for ix,(js,vs) in enumerate(rows):I.extend([ix]*len(js));J.extend(js);V.extend(vs)
 A=sparse.coo_matrix((V,(I,J)),shape=(len(rows),2*m+1)).tocsc()
 r=linprog(np.r_[np.zeros(2*m),1.],A_ub=A,b_ub=rhs,bounds=[*[(v-.75,v+.75) for v in w[:,:2].ravel()],(0,10.5)],method='highs',options={'primal_feasibility_tolerance':1e-9})
 if r.x is None:return None
 return np.c_[off+r.x[:-1].reshape(m,2)[g],a]
def gate():
 k=np.array([4]);f=np.array([1]);w=np.zeros((1,4));fixed=np.array([[-1.22,.6,0.],[.7,-1.30,0.]])
 def candidate(b):
  w[0,3]=np.deg2rad(b);p,_,a,_,_=geom(k,f,w);v=np.r_[np.c_[p,a],fixed];ii,jj=np.indices((4,2));gap=overlaps(v[:,:2],v[:,2],ii.ravel(),4+jj.ravel())[0];return np.min(gap),v
 vals=np.arange(0,-90.01,-.25);score=[candidate(b)[0] for b in vals];best=vals[np.argmax(score)];gap,v=candidate(best);ck=checks(v)
 if score[0]>=-.2 or score[-1]>=-.1 or gap<.005 or not all(t['reason']=='ok' for t in ck.values()):raise ValueError((score[0],score[-1],gap,ck))
 z={'fixture':'hinge pivot fixed; two unit-square stops','flat_gap':score[0],'folded_gap':score[-1],'chosen_degrees':best,'min_stop_gap':gap,'feasible_sampled_degrees':[vals[np.nonzero(np.array(score)>=0)[0][0]],vals[np.nonzero(np.array(score)>=0)[0][-1]]],'v20':ck}
 np.savetxt('control.csv',v,delimiter=',',fmt='%.16g');Path('gate.json').write_text(json.dumps(z,indent=2));print(z)
def actual(seed,mode):
 t=json.load(open('seeds.json'))[seed];k,f,w=param(t);rng=np.random.default_rng(882+seed)
 allcells=np.array(sorted(set(itertools.product(np.arange(8)+.5,repeat=2))-set(map(tuple,np.round(geom(k,f,w)[0],2)))));mid=np.array([geom(k,f,w)[0][geom(k,f,w)[1]==j].mean(0) for j in range(len(k)-1)]);near=np.linalg.norm(mid[:,None]-allcells,axis=2).min(1)
 groups=lines(k,f,w)
 demand=np.zeros(len(k),dtype=bool)
 if mode in ('seven','chord-seven'):demand[np.argsort(near+.15*rng.random(len(near)))[:7]]=1
 if mode=='all':demand[:-1]=1
 lo=w-np.array([.78,.78,.70,1.35]);hi=w+np.array([.78,.78,.70,0.]);hi[demand,3]=-np.deg2rad(6);lo[-1,3]=hi[-1,3]=0.;bound=list(zip(lo.ravel(),hi.ravel()))
 w[:-1,3]=-np.deg2rad(rng.uniform(8,20,len(k)-1));w[:,2]+=np.deg2rad(rng.uniform(-7,7,len(k)))
 if mode.startswith('chord'):
  w,l0=fit(k,f,w,8.07,bound,170,groups,.7);w,l1=fit(k,f,w,7.98,bound,220,groups,.08)
 else:
  w,l0=fit(k,f,w,8.07,bound,145);w,l1=fit(k,f,w,7.98,bound,190)
 p,g,a,_,_=geom(k,f,w)
 def lock_report(p,a):
  ch,_,_=chord(p,a,groups);return [{'axis':'xy'[d],'key':key,'common_interval':delta} for d,key,_,__,delta in ch]
 verified={};locks={'soft':lock_report(p,a)};rig=hard(k,f,w);free=refit(center(np.c_[p,a],8.4),8.4,.75,clearance=1e-6)
 for name,v in [('hinged',rig),('released',None if free is None else free[1])]:
  if v is not None:
   z=checks(v);verified[name]=z;locks[name]=lock_report(v[:,:2],v[:,2])
   if all(x['side'] and float(x['side'])<8 for x in z.values()):np.savetxt(f'candidate_{seed}_{mode}_{name}.csv',v,delimiter=',',fmt='%.16g')
 res={'locks':locks,'seed':seed,'mode':mode,'forced_open':np.where(demand)[0].tolist(),'losses':[l0,l1],'degrees_from_axis':np.rad2deg(a).tolist(),'n_tilt_3deg':int((abs(a)>np.deg2rad(3)-1e-8).sum()),'v20':verified,'hinges_deg':np.rad2deg(w[:-1,3]).tolist()}
 Path(f'run_{seed}_{mode}.json').write_text(json.dumps(res,indent=2));print(seed,mode,res['n_tilt_3deg'],l1['f'],[round(float(z['decimal']['side']),6) if z['decimal']['side'] else None for z in verified.values()],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 else:actual(int(sys.argv[1]),sys.argv[2])
