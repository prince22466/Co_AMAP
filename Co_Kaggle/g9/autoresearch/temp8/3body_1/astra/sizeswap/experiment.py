"""Size SWAP quench: equal total material, nonlocal identity exchanges, no known pose seed."""
import csv,math,json,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog
from scipy.sparse import coo_matrix
from control import sizes
def cold(n,L,rng):
 pts=rng.uniform(.55,L-.55,(150*n,2));chosen=[int(rng.integers(len(pts)))];d=np.ones(len(pts))*999
 for _ in range(1,n):d=np.minimum(d,((pts-pts[chosen[-1]])**2).sum(1));chosen.append(int(np.argmax(d+rng.uniform(0,.15,len(d)))))
 return np.c_[pts[chosen],rng.uniform(-.72,.72,n)]
def radial(n,t):
 z=[]
 for i in range(n//2):
  u=t*F(n//2+i+1,2*(n//2));z.extend(sizes(u))
 if n%2:z.append(F(1))
 assert sum(r*r for r in z)==n
 return z
def comps(q,l):
 n=len(q);i,j=np.triu_indices(n,1);a,b=q[i,2],q[j,2];d=q[j,:2]-q[i,:2];h0=np.c_[np.cos(a),np.sin(a)];h1=np.c_[np.cos(b),np.sin(b)];ax=np.stack([h0,np.c_[-h0[:,1],h0[:,0]],h1,np.c_[-h1[:,1],h1[:,0]]],axis=1);k=np.arange(len(i));dot=np.einsum('ijk,ik->ij',ax,d);c,s=np.cos(a-b),np.sin(a-b);v=abs(c)+abs(s);rad=.5*np.c_[l[i]+l[j]*v,l[i]+l[j]*v,l[j]+l[i]*v,l[j]+l[i]*v];gap=abs(dot)-rad;aix=np.argmax(gap,axis=1);u=ax[k,aix]*np.where(dot[k,aix]>=0,1,-1)[:,None];h=.5*l*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])));return i,j,d,k,c,s,u,aix,gap[k,aix],rad[k,aix],h
def cost(q,l,L,G=True):
 i,j,d,k,c,s,u,kx,gap,rad,h=comps(q,l);emin=np.maximum(3e-6-gap,0);a=q[:,2];ca,sa=np.cos(a),np.sin(a);hp=.5*l*(np.sign(sa)*ca-np.sign(ca)*sa);low=np.maximum(2e-6+h[:,None]-q[:,:2],0);high=np.maximum(2e-6+h[:,None]+q[:,:2]-L,0);val=emin@emin+np.sum(low**2+high**2)
 if not G:return val
 g=np.zeros_like(q);np.add.at(g[:,:2],i,2*emin[:,None]*u);np.add.at(g[:,:2],j,-2*emin[:,None]*u);der=.5*np.where(kx<2,l[j],l[i])*(np.sign(s)*c-np.sign(c)*s);dd=np.einsum('ij,ij->i',d,np.c_[-u[:,1],u[:,0]]);np.add.at(g[:,2],i,2*emin*(der-np.where(kx<2,dd,0)));np.add.at(g[:,2],j,2*emin*(-der-np.where(kx>=2,dd,0)));g[:,:2]+=2*(high-low);g[:,2]+=2*((low+high).sum(1))*hp;return val,g.ravel()
def optimize(q,l,L,its):
 n=len(q);q=q.copy();z=minimize(lambda x:cost(x.reshape(n,3),l,L),q.ravel(),jac=True,method='L-BFGS-B',bounds=[(p-v,p+v)for p,v in zip(q.ravel(),np.tile([1.3,1.3,.80],n))],options={'maxiter':its,'ftol':1e-14,'gtol':3e-8});w=z.x.reshape(n,3);i,j,d,k,c,s,u,kx,gap,rad,h=comps(w,l);rows=np.arange(len(i));idx=np.r_[np.repeat(rows,4),np.repeat(len(i)+np.arange(2*n),2)];jx=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.arange(2*n),np.full(2*n,2*n)].ravel()];vx=np.r_[np.c_[u,-u].ravel(),np.tile([1,-1],2*n)];rhs=np.r_[-rad-4e-7,-np.repeat(h,2)-4e-7];M=coo_matrix((vx,(idx,jx)),shape=(len(rhs),2*n+1)).tocsr()
 z=linprog(np.r_[np.zeros(2*n),1],A_ub=M,b_ub=rhs,bounds=[*(zip(np.repeat(h,2)+4e-7,[L+2]*(2*n))),(0,L+2)],method='highs',options={'primal_feasibility_tolerance':1e-9})
 if not z.success:
  # Certified uniform center-dilation fallback (unchanged for all arms; keep exceptional count).
  xx=w[:,:2];scale=max(1.,np.max((rad+1e-6)/(rad+gap+1e-15)));xx=xx*scale;xx-=np.min(xx-h[:,None],axis=0)-2e-6;E=float(np.max(xx+h[:,None])+2e-6);return E,np.c_[xx,w[:,2]],True
 return z.fun,np.c_[z.x[:-1].reshape(n,2),w[:,2]],False
def margin(q,l,L):
 *_,gap,rad,h=comps(q,l);return min(np.min(gap),np.min(q[:,:2]-h[:,None]),np.min(L-q[:,:2]-h[:,None]))
SCHEDULE=[F(11,100),F(17,200),F(3,50),F(1,25),F(1,50),F(0)]
def run(n,L,seed,arm):
 rng=np.random.default_rng(seed);q=cold(n,L,rng);ix=rng.permutation(n);log=[];T=math.ceil(L)+.37;fb=0
 for k,t in enumerate(SCHEDULE):
  tt=F(0) if arm=='unit'else t;r=np.array([float(x)for x in radial(n,tt)]);ell=r[ix]
  E,q,exc=optimize(q,ell,L,140 if k==len(SCHEDULE)-1 else 62);fb+=exc
  perm=list(map(int,ix));pairs=[rng.choice(n,2,replace=False)for _ in range(48)];evt=[];eligible=legal=0
  if t and E<T:
   # All three arms have the same swap box and same inter-cage proposals/budget.
   # The hard move really is tested on full-size proxy polygons (not softened loss).
   q[:,:2]*=T/E;orig=q.copy();m0=margin(q,ell,T);assert m0>1e-7
   used=set()
   for aa,bb in pairs:
    a,b=int(aa),int(bb);d=float(np.linalg.norm(q[a,:2]-q[b,:2]))
    if a in used or b in used or d<T/3:continue
    eligible+=1;rr=ell.copy();rr[a],rr[b]=rr[b],rr[a];m1=margin(q,rr,T)
    if m1<=1e-7 or abs(rr[a]-ell[a])<1e-6:continue
    legal+=1
    if arm=='swap'and len(evt)<3:
     ix[a],ix[b]=ix[b],ix[a];ell=rr;evt.append([a,b,d,float(m1)]);used|={a,b}
   # Fixed and unit have the same expansion and physical-refit schedule; no proxy comparison to S13.
  else:orig=None;m0=None
  log.append(dict(t=str(tt),E=float(E),perm=perm,eligible=eligible,legal=legal,events=evt,before=None if not evt else orig.tolist(),initial_margin=None if m0 is None else float(m0)))
 side=float(E);assert margin(q,ell,E)>2e-7 and np.all(ell==1)
 return q,dict(seed=seed,n=n,arm=arm,true_side=side,stage=log,lp_fallbacks=int(fb))
if __name__=='__main__':
 n=int(sys.argv[1]);L=float(sys.argv[2]);seed0=1201;N=12;out=Path(f'n{n}');out.mkdir(exist_ok=True);data=[]
 for seed in range(seed0,seed0+N):
  for arm in ['unit','fixed','swap']:
   q,z=run(n,L,seed,arm);data.append(z);np.savetxt(out/f'{arm}_{seed}.csv',q,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
  print(n,seed,[(r['arm'],round(r['true_side'],6),sum(len(s['events'])for s in r['stage']))for r in data[-3:]],flush=True)
 (out/'traces.json').write_text(json.dumps(data))
