"""Low-rank factor solve for a complex Gram lift (not a convex SDP certificate)."""
from pathlib import Path
import math,json,sys
import numpy as np
from scipy.optimize import minimize
from physical import start,finish
II={}
def idx(n):
 if n not in II:II[n]=np.triu_indices(n,1)
 return II[n]
def pack(p,w):return np.stack((p.real,p.imag,w.real,w.imag)).ravel()
def unwrap(t,n,r):
 a,b,c,d=t.reshape(4,n,r);p=a+1j*b;w=c+1j*d;norm=np.sqrt((abs(w)**2).sum(1));u=w/np.maximum(norm[:,None],1e-14);return p,w,norm,u
def ip(x,y):return np.sum(x.conj()*y,axis=1)
def matrixparts(p,u):
 i,j=idx(len(p));d=p[j]-p[i];z=ip(u[i],u[j]);ti=ip(u[i],d);tj=ip(u[j],d);v=np.stack((ti.real,ti.imag,tj.real,tj.imag),axis=1);k=np.argmax(abs(v),axis=1);K=np.arange(len(k));r=.5*(1+abs(z.real)+abs(z.imag));return i,j,d,z,v,k,K,r
def loss(t,n,R,L,pen,grad=True):
 p,w,norm,u=unwrap(t,n,R);i,j,d,z,v,k,K,r=matrixparts(p,u);sg=np.where(v[K,k]>=0,1,-1);err=np.maximum(3e-6+r-abs(v[K,k]),0);E=float(err@err);q=p[:,0];s=u[:,0];h=.5*(abs(s.real)+abs(s.imag));wallx=np.maximum(abs(q.real)+h+2e-6-L/2,0);wally=np.maximum(abs(q.imag)+h+2e-6-L/2,0);E+=float(wallx@wallx+wally@wally);rad=np.maximum(np.sum(abs(p)**2,axis=1)-L*L/2,0);E+=float(rad@rad)/L**2
 hidden=np.sum(abs(p[:,1:])**2)/(L**2/4)+np.sum(abs(u[:,1:])**2);E+=pen*hidden
 if not grad:return E
 ee=2*err[:,None];coef=sg*np.where(k%2,1j,1.);a=np.where(k<2,i,j);gd=coef[:,None]*u[a];gu=np.zeros_like(w);gp=np.zeros_like(p)
 sr=np.sign(z.real);si=np.sign(z.imag);np.add.at(gu,i,.5*ee*(sr-1j*si)[:,None]*u[j]);np.add.at(gu,j,.5*ee*(sr+1j*si)[:,None]*u[i]);np.add.at(gu,a,-ee*np.conj(coef)[:,None]*d);np.add.at(gp,i,ee*gd);np.add.at(gp,j,-ee*gd)
 gp[:,0]+=2*(wallx*np.sign(q.real)+1j*wally*np.sign(q.imag));gu[:,0]+=(wallx+wally)*(np.sign(s.real)+1j*np.sign(s.imag));gp+=4*rad[:,None]*p/L**2;gp[:,1:]+=2*pen*p[:,1:]/(L**2/4);gu[:,1:]+=2*pen*u[:,1:];gw=(gu-u*np.real(ip(u,gu))[:,None])/np.maximum(norm[:,None],1e-14)
 return E,pack(gp,gw)
def gramstats(p,u,L):
 V=np.vstack((np.eye(1,p.shape[1]),p/(L/2),u));v=np.linalg.eigvalsh(V.conj().T@V);return [float(z)for z in v[::-1]]
def fit(n,L,seed,R):
 rng=np.random.default_rng(seed+994);q=start(n,L,seed);p=np.zeros((n,R),complex);w=np.zeros_like(p);p[:,0]=q[:,0]-L/2+1j*(q[:,1]-L/2);w[:,0]=np.exp(1j*q[:,2]);p[:,1:]=.18*(rng.normal(size=(n,R-1))+1j*rng.normal(size=(n,R-1)));w[:,1:]=.17*(rng.normal(size=(n,R-1))+1j*rng.normal(size=(n,R-1)))
 t=pack(p,w);trace=[];steps=[(.01,65),(.04,65),(.16,65),(.64,65),(2.56,65)]
 for pen,it in steps:
  z=minimize(lambda x:loss(x,n,R,L,pen),t,jac=True,method='L-BFGS-B',options={'maxiter':it,'ftol':2e-14,'gtol':3e-8});t=z.x;p,w,no,u=unwrap(t,n,R);trace.append(dict(penalty=pen,evaluations=z.nfev,residual=loss(t,n,R,L,0,False),spectrum=gramstats(p,u,L),min_observed_axis=float(np.min(abs(u[:,0])))))
 # Project to the frame anchored by the container's actual e (not rotating the box).
 q=np.c_[p[:,0].real+L/2,p[:,0].imag+L/2,np.angle(u[:,0])];tt=pack((q[:,0]-L/2+1j*(q[:,1]-L/2))[:,None],np.exp(1j*q[:,2])[:,None]);z=minimize(lambda x:loss(x,n,1,L,0),tt,jac=True,method='L-BFGS-B',options={'maxiter':140,'ftol':2e-14,'gtol':3e-8});p,w,no,u=unwrap(z.x,n,1);q=np.c_[p[:,0].real+L/2,p[:,0].imag+L/2,np.angle(u[:,0])];side,pose=finish(q,None,L+1.6);return side,pose,dict(seed=seed,R=R,side=side,last_evaluations=z.nfev,trace=trace)
def micro():
 # Rank 2, both centers and axes entirely on a hidden orthogonal complex axis.
 # Physical 2 squares in side 1.5 impossible: center spread in each axis <=.5,
 # squared Euclidean separation <=.5 <1, by the inscribed unit disks.
 p=np.array([[0,-.55],[0,.55]],complex);u=np.array([[0,1],[0,1]],complex);t=pack(p,u);assert loss(t,2,2,1.5,0,False)==0;assert 2<1.5**2 and 2*(1.5-1)**2<1
 # Independent rank-1 reference: full polygon check on actual corners via all four
 # signed axes and all corresponding corner projections, not the Gram shortcut.
 rng=np.random.default_rng(991);q=rng.normal(size=7)+1j*rng.normal(size=7);a=np.exp(1j*rng.normal(size=7));corn=q[:,None]+a[:,None]*np.array([.5+.5j,.5-.5j,-.5-.5j,-.5+.5j])[None,:];i,j,d,z,v,k,K,rad=matrixparts(q[:,None],a[:,None]);seen=[]
 for b,(i0,j0)in enumerate(zip(i,j)):
  gs=[]
  for ax in (a[i0],1j*a[i0],a[j0],1j*a[j0]):
   ai=(corn[i0]*ax.conjugate()).real;aj=(corn[j0]*ax.conjugate()).real;gs.append(max(ai.min()-aj.max(),aj.min()-ai.max()))
  seen.append(abs((abs(v[b,k[b]])-rad[b])-max(gs)))
 assert max(seen)<2e-14
 # End-to-end gradient of rank-2 proxy on noisy generic data (not its feasible example).
 p=rng.normal(size=(7,2))+1j*rng.normal(size=(7,2));w=rng.normal(size=(7,2))+1j*rng.normal(size=(7,2));t=pack(p,w);d=rng.normal(size=len(t));d/=np.linalg.norm(d);E,g=loss(t,7,2,3.8,.12);h=1e-6;fd=(loss(t+h*d,7,2,3.8,.12,False)-loss(t-h*d,7,2,3.8,.12,False))/(2*h);assert abs(fd-g@d)<2e-7
 return dict(pseudo_side=1.5,pseudo_constraint_error=0,rank1_corner_residual=max(seen),rank2_directional_gradient_error=abs(float(fd-g@d)))
if __name__=='__main__':
 n=int(sys.argv[1]);L=float(sys.argv[2]);print(micro());dd=Path(f'n{n}');dd.mkdir(exist_ok=True);data=[]
 for seed in range(3101,3113):
  for R in [1,3]:
   s,p,z=fit(n,L,seed,R);data.append(z);np.savetxt(dd/f'r{R}_{seed}.csv',p,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
  print(n,seed,[(v['R'],round(v['side'],6))for v in data[-2:]],flush=True)
 (dd/'traces.json').write_text(json.dumps(data))
