"""Finite-volume positive density on (bearing,x,y); exclusion operator by multichannel FFT."""
import math,numpy as np
from scipy import fft
from scipy.spatial import cKDTree
def conflicts(v,uu,pad=3e-6):
 dx=uu[:,0]-v[0];dy=uu[:,1]-v[1];c,s=np.cos(uu[:,2]),np.sin(uu[:,2]);co,si=np.cos(v[2]),np.sin(v[2]);r=.5*(1+abs(co*c+si*s)+abs(si*c-co*s))+pad
 return np.maximum.reduce([abs(dx*co+dy*si),abs(dy*co-dx*si),abs(dx*c+dy*s),abs(dy*c-dx*s)])<r
class Field:
 def __init__(self,L,nxy=10,ang=8):
  self.L=L;self.a=np.arange(ang,dtype=float)*np.pi/(2*ang);self.angle_count=ang
  self.m=math.ceil((L-1)*nxy)+1;self.h=(L-1-8e-6)/(self.m-1);self.x=.500004+np.arange(self.m)*self.h
  x,y=np.meshgrid(self.x,self.x,indexing='ij');a=self.a;w=.5*(abs(np.cos(a))+abs(np.sin(a)));self.allowed=(np.minimum.reduce([x,y,L-x,L-y])[None,:,:]>=w[:,None,None]+3e-6)
  self.phys=np.array(np.broadcast_arrays(x[None,:,:],y[None,:,:],a[:,None,None])).transpose(1,2,3,0).copy()
  r=math.ceil(1.416/self.h);P=fft.next_fast_len(self.m+r);self.P=P
  iv=np.arange(-r,r+1);i,j=np.meshgrid(iv,iv,indexing='ij');dx,dy=self.h*i,self.h*j
  ks=np.zeros((ang,ang,P,P),dtype=np.float32)
  for ia,aa in enumerate(a):
   for ib,bb in enumerate(a):
    co,si=np.cos(aa),np.sin(aa);c,s=np.cos(bb),np.sin(bb);rr=.5*(1+abs(co*c+si*s)+abs(si*c-co*s))+3e-6
    clash=np.maximum.reduce([abs(dx*co+dy*si),abs(dy*co-dx*si),abs(dx*c+dy*s),abs(dy*c-dx*s)])<rr
    ks[ia,ib,i%P,j%P]=clash
  self.K=fft.rfft2(ks,axes=(-2,-1),workers=1)
 def mu(self,x):
  f=fft.rfft2(x,s=(self.P,self.P),axes=(-2,-1),workers=1);g=np.einsum('ijxy,jxy->ixy',self.K,f,optimize=False);return fft.irfft2(g,s=(self.P,self.P),axes=(-2,-1),workers=1)[:,:self.m,:self.m]
 def solve(self,rng,it=180):
  noise=np.exp(.9*rng.normal(size=self.allowed.shape));rho=(noise*self.allowed).astype(np.float32);rho/=rho.sum()
  init=rho.copy();log=[];step=1.6
  for k in range(it):
   mu=self.mu(rho);f=float(np.sum(rho*mu));log.append(f)
   # Relative entropic regularizer anneals to zero. Numerically center gradient.
   temp=.10*max(0.,1-k/(.65*it))**1.5
   energy=mu/f+temp*np.log(np.maximum(rho,1e-25));energy-=np.sum(rho*energy);nxt=rho*np.exp(np.clip(-step*energy,-12,12));nxt+=self.allowed*(2e-12 if k<it*.8 else 1e-20);rho=nxt/nxt.sum()
  return init,rho,log+[float(np.sum(rho*self.mu(rho)))]
def candidates(o,x,maxsites=1800):
 # Full-field peak count diagnostic, independent of target n. Keep a stratified
 # support on large cases so the exact discrete rounding does not become quadratic in pixels.
 valid=np.flatnonzero(o.allowed.ravel());n=len(valid);a=o.phys.reshape(-1,3)
 if n>maxsites:
  grid=diverse(o,x,maxsites)
  valid=grid
 wt=x.ravel()[valid].astype(float);wt/=wt.sum();return a[valid],wt,valid
def diverse(o,x,cap):
 flat=x.ravel();ok=np.flatnonzero(o.allowed.ravel());q=np.argpartition(flat[ok],-cap)[-cap:];return ok[q]
def peak(o,x):
 from scipy.ndimage import maximum_filter
 m=x.sum(0);mx=maximum_filter(m,size=2*max(1,int(.28/o.h))+1,mode='constant');ii,jj=np.where((m==mx)&(m>m.max()*.08))
 order=np.argsort(m[ii,jj])[::-1];pts=[]
 for z in order:
  i,j=ii[z],jj[z]
  if all((i-u)**2+(j-v)**2>(.48/o.h)**2 for u,v in pts):pts.append((i,j))
 return len(pts)
def gram(q):
 n=len(q);G=np.zeros((n,n),dtype=bool)
 for l,rr in enumerate(cKDTree(q[:,:2]).query_ball_point(q[:,:2],1.416)):
  v=np.array(rr);G[l,v]=conflicts(q[l],q[v])
 return G
def decode(o,x,seed=0,cap=1800,nt=3):
 q,w,idx=candidates(o,x,cap);G=gram(q);fl=G.astype(np.float32);mu=fl@w.astype(np.float32);fin=float(w@mu);n=len(w);rr=np.random.default_rng(seed);solutions=[]
 # Exact mass coalescence (modulo explicitly measured floating point errors).
 # When Gij=1=Gii=Gjj the quadratic along a mass exchange has zero curvature.
 # Therefore moving all mass to the site with lower (G w)_i cannot increase f.
 for tt in range(nt):
  v=w.copy();m=fl@v.astype(np.float32);live=np.ones(n,bool);order=rr.permutation(n)
  for i0 in order:
   i=i0
   if not live[i]:continue
   while live[i]:
    b=np.where(live&G[i])[0];b=b[b!=i]
    if not len(b):break
    j=b[rr.integers(len(b))]
    keep,dead=(i,j)if m[i]<=m[j] else (j,i);df=v[dead];m+=df*(fl[:,keep]-fl[:,dead]);v[keep]+=df;v[dead]=0;live[dead]=False;i=keep
  sol=np.where(live)[0];assert G[np.ix_(sol,sol)].sum()==len(sol)
  # A maximal extension over the *full* density domain, not only the retained support.
  full=o.phys.reshape(-1,3);use=np.flatnonzero(o.allowed.ravel());pool=full[use];ref=q[sol].tolist();free=np.ones(len(pool),bool)
  for s in ref:free&=~conflicts(s,pool)
  for j in np.argsort(x.ravel()[use])[::-1]:
   if not free[j]:continue
   v0=pool[j];ref.append(v0.tolist());free&=~conflicts(v0,pool)
  solutions.append((np.array(ref),len(sol),float(v@v)))
 best=max(solutions,key=lambda s:len(s[0]));return best[0],dict(retained=len(q),objective=fin,guaranteed=math.ceil(1/fin-2e-5),rounded_before_extension=best[1],after=len(best[0]),end_objective=best[2],peak_count=peak(o,x))
