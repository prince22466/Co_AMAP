from core import *
from physical import relax,finish
from scipy.optimize import least_squares
def support(t,a,sg=1):# tangent interval of extremal feature in oriented direction sg*n
 n=UNIT[t%48];u=UNIT[a%48];v=1j*u;ang=(t-a)%48;ze1=ang%24==12;ze2=ang%24==0;o=.5*sg*((0 if ze1 else np.sign((n.conjugate()*u).real))*u+(0 if ze2 else np.sign((n.conjugate()*v).real))*v)
 return float((n.conjugate()*o).real*sg),float((n.conjugate()*o).imag),.5*(int(ze1)*abs((n.conjugate()*u).imag)+int(ze2)*abs((n.conjugate()*v).imag))
def embed(A,E,L):
 n=len(A);M=[];b=[];num=2*n+1
 def eq(v,r):
  M.extend([np.r_[v,-1],np.r_[-v,-1]]);b.extend([r,-r])
 for i,j,t in E:
  f=UNIT[t%48];z=np.zeros(2*n);z[2*i:2*i+2]=[f.real,f.imag];hi,oi,wi=support(t,A[i],1)
  if j<0:eq(z,L/2-hi);continue
  z[2*i:2*i+2]*=-1;z[2*j:2*j+2]=[f.real,f.imag];hj,oj,wj=support(t,A[j],-1);eq(z,hi+hj)
  T=np.zeros(2*n);T[2*i:2*i+2]=[f.imag,-f.real];T[2*j:2*j+2]=[-f.imag,f.real];M.extend([np.r_[T,-1],np.r_[-T,-1]]);b.extend([oi-oj+wi+wj,oj-oi+wi+wj])
 h=.5*(abs(UNIT[np.array(A)%48].real)+abs(UNIT[np.array(A)%48].imag));bounds=[(-L/2+s,L/2-s)for s in np.repeat(h,2)]+[(0,L)];res=linprog(np.r_[np.zeros(2*n),1],A_ub=np.asarray(M),b_ub=b,bounds=bounds,method='highs');assert res.success;q=np.c_[res.x[:-1].reshape(n,2)+L/2,np.array(A)*TAU/48];slack=float(res.fun)
 # Unchanged matched physical true-polygon refit, no forces passed. The part
 # of the designed skeleton that survived this unconstrained step is measured.
 z=relax(q,L,None,iterations=200);sol=finish(z,None,L+3)
 if sol is None:
  rad=.5*(1+abs(np.cos(z[:,2,None]-z[:,2]))+abs(np.sin(z[:,2,None]-z[:,2])));k,l=np.triu_indices(n,1);u=np.exp(1j*z[:,2]);d=(z[l,0]-z[k,0])+1j*(z[l,1]-z[k,1]);di=d*u[k].conj();dj=d*u[l].conj();factor=np.max((1e-6+rad[k,l])/np.maximum(1e-8,np.maximum.reduce([abs(di.real),abs(di.imag),abs(dj.real),abs(dj.imag)])));z[:,:2]*=max(factor,1);h=.5*(abs(u.real)+abs(u.imag));z[:,:2]-=np.min(z[:,:2]-h[:,None],axis=0)-2e-6;side=float(np.max(z[:,:2]+h[:,None])+2e-6);sol=(side,z)
 return sol[1],slack
def feature(d,corners,sg):
 pr=(d.conjugate()*corners).real;near=np.max(sg*pr)-sg*pr<=1e-8;tr=(d.conjugate()*corners[near]).imag;return np.max(sg*pr),tr.min(),tr.max()
def support_matches(q,A,E):
 u=np.exp(1j*q[:,2]);z=q[:,0]+1j*q[:,1];C=z[:,None]+u[:,None]*np.array([.5+.5j,.5-.5j,-.5-.5j,-.5+.5j])[None,:]; xmin,xmax=C.real.min(),C.real.max();ymin,ymax=C.imag.min(),C.imag.max();count=0;walls=0
 for i,j,t in E:
  if j<0:
   d=UNIT[t%48];vv=(d.conjugate()*C[i]).real.max();target={0:xmax,12:ymax,24:-xmin,36:-ymin}[t];m=abs(vv-target)<.025;count+=m;walls+=m;continue
  owner=i if (t-A[i])%12==0 else j;d=UNIT[(t-A[owner])%48]*u[owner];hi,l1,r1=feature(d,C[i],1);hj,l2,r2=feature(d,C[j],-1);gp=-hj-hi;tx=max(l1,l2)-min(r1,r2);count+=abs(gp)<.025 and tx<.025
 return int(count),int(walls)
def run(n,L):
 D=json.load(open(f'catalog{n}.json'));eligible=sorted((r for r in D if r['minforce']>1e-7),key=lambda r:-r['minforce'])[:12];rng=np.random.default_rng(55000+n);used={r['seed']for r in eligible};pairs=[]
 for r in eligible:
  A,E=diagram(n,r['seed']);z0=sum(a%12==0 for a in A);cands=[s for s in D if s['seed']not in used and s['contacts']==r['contacts']];k=min(abs(z0-sum(a%12==0 for a in diagram(n,s['seed'])[0]))for s in cands);pool=[s for s in cands if abs(z0-sum(a%12==0 for a in diagram(n,s['seed'])[0]))==k];d=pool[rng.integers(len(pool))];used.add(d['seed']);pairs.append([r,d])
 if len(pairs)<12:raise RuntimeError('unclear catalogue')
 out=[];dd=Path(f'n{n}');dd.mkdir(exist_ok=True)
 for ix,pair in enumerate(pairs):
  for arm,r in zip(['pressure','random'],pair):
   A,E=diagram(n,r['seed']);st=time.perf_counter();q,e=embed(A,E,L);elapsed=time.perf_counter()-st;count,wall=support_matches(q,A,E);s=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])));side=float(np.max(np.max(q[:,:2]+s[:,None],axis=0)-np.min(q[:,:2]-s[:,None],axis=0)));np.savetxt(dd/f'{arm}_{ix}.csv',q,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');out.append(dict(arm=arm,pair=ix,seed=r['seed'],A=A,E=E,minforce=r['minforce'],embed_initial_slack=e,total_contacts=len(E),close_contacts=count,close_wall_incidents=wall,true_side=side,physical_seconds=elapsed))
  print(n,ix,[(r['arm'],r['minforce'],round(r['true_side'],6),r['close_contacts'])for r in out[-2:]],flush=True)
 (dd/'traces.json').write_text(json.dumps(out))
if __name__=='__main__':
 n=int(sys.argv[1]);L=float(sys.argv[2]);run(n,L)
