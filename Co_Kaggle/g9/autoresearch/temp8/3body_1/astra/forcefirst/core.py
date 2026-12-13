"""Generate combinatorial annulus graphs; compass scaffold has no physical scale."""
import math,json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
TAU=math.pi*2;UNIT=np.exp(1j*TAU*np.arange(48)/48)
def normtick(z):return int(round(np.angle(z)/TAU*48))%48
def diff(a,b):return abs((a-b+24)%48-24)
def pressure(A,edges):
 n=len(A);E=len(edges);F=np.zeros((3*n,E));sl=[];wall=[[]for _ in range(4)]
 for e,(i,j,t) in enumerate(edges):
  if j<0: wall[t//12].append(e)
  for b,tt in [(i,(t+24)%48)]+([]if j<0 else[(j,t%48)]):
   f=UNIT[tt];u=UNIT[A[b]%48];v=1j*u;ang=(tt-A[b])%48;k=(ang%12==0);d1=(f.conjugate()*u).real;d2=(f.conjugate()*v).real;r=-.5*((0 if ang%24==12 else np.sign(d1))*u+(0 if ang%24==0 else np.sign(d2))*v);F[3*b:3*b+3,e]=[f.real,f.imag,(r.conjugate()*f).imag]
   if k:sl.append((e,3*b+2))
 K=E+len(sl)+1;eq=np.zeros((3*n+1,K));eq[:-1,:E]=F;eq[-1,:E]=1
 for k,(e,row) in enumerate(sl):eq[row,E+k]=1
 uv=np.zeros((2*len(sl)+E,K));rhs=np.zeros(len(uv))
 for k,(e,row)in enumerate(sl):uv[2*k:2*k+2,e]=-.5;uv[2*k,E+k]=1;uv[2*k+1,E+k]=-1
 for i in range(E):uv[2*len(sl)+i,i]=-1;uv[2*len(sl)+i,-1]=1
 lp=linprog(np.r_[np.zeros(K-1),-1],A_ub=uv,b_ub=rhs,A_eq=eq,b_eq=np.r_[np.zeros(3*n),1],bounds=[(0,None)]*E+[(None,None)]*len(sl)+[(0,1)],method='highs',options={'primal_feasibility_tolerance':1e-9})
 if not lp.success:return dict(minforce=0.,balanced=False)
 x=lp.x;return dict(minforce=float(x[-1]),balanced=True,equality_error=float(np.max(abs(eq@x-np.r_[np.zeros(3*n),1]))),worst_inequality=float(np.max(uv@x)),wall_loads=[float(sum(x[i]for i in w))for w in wall],forces=x[:E].tolist(),torques=x[E:-1].tolist())
def diagram(n,seed):
 rng=np.random.default_rng(seed);K=8 if n==11 else 12;inside=n-K;bits=np.ones(4,int)
 for _ in range(K-4):
  ix=[i for i in range(4)if bits[i]<4];bits[int(rng.choice(ix))]+=1
 verts=[-1-1j,1-1j,1+1j,-1+1j];wall_ticks=[36,0,12,24];P=[];W=[];I=[]
 for k,m in enumerate(bits):
  for t in range(m):
   idx=len(P);P.append((verts[k]*(m-t)+verts[(k+1)%4]*t)/m);W.append((idx,-1,wall_ticks[k]))
   if t==0:W.append((idx,-1,wall_ticks[(k-1)%4]))
 phi=rng.uniform(-.45,.45);rad=rng.uniform(.25,.55,inside);P.extend(rad*np.exp(1j*(TAU*np.arange(inside)/inside+phi)));P=np.array(P);edges=set()
 def add(i,j):edges.add(tuple(sorted((i% n,j% n))))
 for i in range(K):add(i,(i+1)%K)
 for j in range(inside):add(K+j,K+(j+1)%inside)
 for i in range(K):
  ix=np.argsort(np.abs(P[K:]-P[i]));add(i,K+ix[0])
  if rng.random()<.30:add(i,K+ix[1])
 for j in range(inside):
  for i in np.argsort(abs(P[:K]-P[j+K]))[:2]:add(i,j+K)
 A=[int(z)for z in rng.choice([0,0,0,0,2,-2,4,-4,6],K)]+[int(z)for z in rng.choice([0,0,2,-2,4,-4,6],inside)]
 H=[]
 for i,j in sorted(edges):
  hint=normtick(P[j]-P[i]);ticks=sorted(set((a+12*k)%48 for a in [A[i],A[j]]for k in range(4)));best=min(diff(hint,t)for t in ticks);ts=[t for t in ticks if diff(hint,t)<=best+rng.choice([0,2,4])];t=int(rng.choice(ts));H.append((int(i),int(j),t))
 return A,H+W
def five():
 A=[0]*4+[6];V=[-1-1j,1-1j,1+1j,-1+1j];E=[]
 for i,z in enumerate(V):
  E.append((4,i,normtick(z)));E.append((i,-1,0 if z.real>0 else 24));E.append((i,-1,12 if z.imag>0 else 36))
 return A,E
def catalog(n,N=1000):
 out=[];start=time.perf_counter()
 for i in range(N):
  A,E=diagram(n,n*10000+i);p=pressure(A,E);out.append(dict(seed=n*10000+i,contacts=len(E),minforce=p['minforce'],balanced=p['balanced']))
 return out,time.perf_counter()-start
if __name__=='__main__':
 A,E=five();print('five',pressure(A,E));D=E.copy();D[0]=(4,0,(D[0][2]+24)%48);print('bad',pressure(A,D));print('rattler',pressure([0,0,3],[(0,1,0)]))
 for n in (11,18):
  z,t=catalog(n);Path(f'catalog{n}.json').write_text(json.dumps(z));print(n,len(z),sum(r['minforce']>1e-7 for r in z),sum(r['balanced']for r in z),max(r['minforce']for r in z),t,flush=True)
