"""Dipole-slip defect field, local compatible edge embedding, vacancy choice, and free geometric compression."""
import numpy as np,itertools,json,sys,warnings
from pathlib import Path
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy import sparse
from refit import checks,refit
from pilot import center,half,margin
from relax import relax
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
def slip(xy,a,b):
 z=xy[:,0]+1j*xy[:,1];return np.angle((z-complex(*a))/(z-complex(*b)))/(2*np.pi)
def winding(z,c):
 ang=np.angle(z-c);return float(np.sum(np.angle(np.exp(1j*(np.roll(ang,-1)-ang))))/(2*np.pi))
def theta_metric(ang,L=8.98):
 a=(ang+np.pi/4)%(np.pi/2)-np.pi/4;c=np.cos(a);s=abs(np.sin(a));q=L/9+1e-8
 return np.minimum(1/c,(s+c-q)/np.maximum(c*s,1e-13))
def fields(x,ds,amp):
 U=np.zeros_like(x);phase=np.zeros(len(x));amp=np.deg2rad(amp)
 for a,b,vec,orient in ds:
  t=slip(x,a,b);U+=t[:,None]*np.array(vec);phase+=orient*t
 return x+U,amp*np.tanh(6*phase),U
def embedded(x,y,a):
 # A least-squares strain repair on temporary near neighbors in the *slipped* lattice. Domain discontinuities
 # may alter the integer lattice increment or remove a bond. This graph is discarded for final compression.
 n=len(x);i,j=np.triu_indices(n,1);d=y[j]-y[i];ang=(a[i]+a[j])/2;u=np.c_[np.cos(ang),np.sin(ang)];v=np.c_[-u[:,1],u[:,0]]
 co=np.rint(np.c_[np.sum(d*u,1),np.sum(d*v,1)]);want=co[:,0,None]*u+co[:,1,None]*v;err=np.linalg.norm(want-d,axis=1)
 mask=(np.linalg.norm(d,axis=1)<1.70)&(np.sum(abs(co),1)==1)&(abs(a[i]-a[j])<.43)&(err<.70)
 i,j,want=i[mask],j[mask],want[mask];B=np.zeros((len(i),n));B[np.arange(len(i)),j]=1;B[np.arange(len(i)),i]=-1
 M=np.r_[B,.45*np.eye(n)];rhs=np.r_[want,.45*y];return np.linalg.lstsq(M,rhs,rcond=None)[0],len(i)
def vacancies(y,a,K,k,L):
 n=len(y);i,j=np.triu_indices(n,1);p=np.c_[y,a];pen=np.maximum(-margin(p[i],p[j]),0.)**2;ids=np.flatnonzero(pen>1.e-7);i,j=i[ids],j[ids];pen=pen[ids];q=len(pen);h=half(a[:,None]);wall=np.sum(np.maximum(0,h-y)**2+np.maximum(0,y+h-L)**2,axis=1)
 # decision v_i=keep. Realize exactly six holes on distinct rows & columns; enforce the *actual* orientation budget, not just tilt count.
 A=[];lo=[];hi=[]
 def add(row,l,h):A.append(row);lo.append(l);hi.append(h)
 def row():return np.zeros(n+q)
 r=row();r[:n]=1;add(r,k,k)
 for d in [0,1]:
  for key in range(K):
   r=row();r[np.flatnonzero((np.indices((K,K))[d].ravel()==key))]=1;add(r,K-1,K)
 r=row();r[:n]=theta_metric(a,L);add(r,-np.inf,8*L-.001)
 for e,(u,v) in enumerate(zip(i,j)):
  r=row();r[[u,v]]=1;r[n+e]=-1;add(r,-np.inf,1)
 ret=milp(np.r_[wall+2e-6*np.arange(n)/n,pen],integrality=np.r_[np.ones(n),np.zeros(q)],bounds=Bounds(0,1),constraints=LinearConstraint(sparse.csc_matrix(A),lo,hi),options={'threads':1,'time_limit':1.5})
 if ret.x is None:return [],ret.message
 return np.flatnonzero(ret.x[:n]>.5).tolist(),ret.message
def locks(x,p,L):
 a=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4;c=np.cos(a);s=abs(np.sin(a));q=L/9+1e-8;R=.5*(c+s)-q*c*s;out=[]
 for d in (0,1):
  for key in np.unique(x[:,d]):
   ii=x[:,d]==key
   if ii.sum()!=9:continue
   out.append([d,float(key),float(np.min(p[ii,d]+R[ii])-np.max(p[ii,d]-R[ii]))])
 return out
def fit(p,stage,prior,L,control=False,guardangles=False):
 seq=[];q=p.copy()
 for size,budget,it in stage:
  q=center(q,size);fix={}
  if guardangles:
   # Throughout fitting, retain sufficiently tilted prior tiles; dynamic SAT contacts allow all translations, others' bearings change freely.
   fix={i:float(a) for i,a in enumerate(prior) if abs(a)>np.deg2rad(28)}
  q,g,w=relax(q,size,it,budget,.35,angle_hold=fix);seq.append(dict(target=size,overlap=g,wall=w))
 record={};best=None
 for cap in ([L,3.10] if control else [L,8.99999999,9.95]):
  z=refit(center(q,cap),cap,.82,clearance=1.5e-6);r=None
  if z is not None:
   v=z[1];r=checks(v)
   if not all(t['reason']=='ok' for t in r.values()):r=None
   elif best is None or float(r['decimal']['side'])<best[0]:best=(float(r['decimal']['side']),v)
  record[str(cap)]=r
 return dict(trace=seq,hard=record),best,q
def gate():
 # Core winding and physical mixed packing controls are independent: no coordinates optimized outside this script.
 z=np.exp(1j*2*np.pi*np.arange(128)/128)*.2
 def q(z):return np.angle((z-.6)/(z+.6))
 D=[float(np.angle(np.exp(1j*(np.roll(q(z+c),-1)-q(z+c)))).sum()/(2*np.pi)) for c in [.6,-.6,2.]]
 if not np.allclose(D,[1,-1,0],atol=1e-12):raise ValueError(D)
 x=np.array([[.5,.5],[2.5,.5],[.5,2.5],[2.5,2.5],[1.5,1.5]]);ds=[([1.23,1.52],[1.78,1.52],[.65,.10],1)]
 y,a,U=fields(x,ds,45);m=np.array([max(abs(x1-1.5),abs(y1-1.5)) for x1,y1 in x]);a*=np.exp(-2*m**2);p=np.c_[y,a];r,b,_=fit(p,[(2.82,.57,220),(2.72,.45,320)],a,2.72,True)
 if b is None or b[0]>=2.72:raise ValueError((D,r))
 np.savetxt('control.csv',b[1],delimiter=',',fmt='%.16g');out={'dipole_windings':D,'start':p.tolist(),'result':r};Path('gate.json').write_text(json.dumps(out,indent=2));print('gate',D,b[0],flush=True)
def test(label,ds,amp):
 K=9;L=8.98;x=np.array(list(itertools.product(np.arange(K)+.5,repeat=2)));y,a,U=fields(x,ds,amp);y,links=embedded(x,y,a);good,status=vacancies(y,a,K,75,L)
 if not good:
  z=dict(label=label,preflight=status,worst_possible_budget=float(np.sort(theta_metric(a,L))[:75].sum()),amp=amp);Path(label+'.json').write_text(json.dumps(z));print(label,z);return
 ids=np.array(good);r=dict(label=label,ds=ds,amp=amp,preflight=status,temporary_bonds=links,kept=good,slice_budget=float(sum(theta_metric(a[ids],L))),slice_ceiling=8*L,n_tilt_3=int(sum(abs(a[ids])>=np.deg2rad(3))),n_tilt_28=int(sum(abs(a[ids])>=np.deg2rad(28))),arms={})
 for key,y0,a0 in [('no_slip',x,a),('dipole',y,a)]:
  p=np.c_[y0[ids],a0[ids]];init=locks(x[ids],p,L);s,b,soft=fit(p,[(9.16,.52,240),(9.03,.49,260),(L,.46,300)],a[ids],L,guardangles=True);s['initial_locks']=init
  if b is not None:
   s['side']=b[0];s['final_slice_budget']=float(sum(theta_metric(b[1][:,2],L)));s['final_locks']=locks(x[ids],b[1],L);np.savetxt(label+'_'+key+'.csv',b[1],delimiter=',',fmt='%.16g')
  from free import repair
  qq,rr,bb=repair(soft);s['released']=rr
  if bb is not None:
   rr['side']=bb[0];rr['final_locks']=locks(x[ids],bb[1],L);rr['final_slice_budget']=float(sum(theta_metric(bb[1][:,2],L)));np.savetxt(label+'_'+key+'_free.csv',bb[1],delimiter=',',fmt='%.16g')
  np.savetxt(label+'_'+key+'_soft.csv',qq,delimiter=',',fmt='%.16g')
  r['arms'][key]=s;print(label,key,s.get('side'),rr.get('side'),len(init),sum(t[2]>0 for t in init),flush=True)
 Path(label+'.json').write_text(json.dumps(r,indent=2))
# Branch-cut pairs target distinct interior half planes. All displacements/bearings built from analytic fields.
A=[([1.4,2.1],[7.65,7.25],[1.42,.3],1),([2.3,7.6],[7.15,1.2],[-.25,1.45],-1)]
B=[([.84,4.2],[8.05,5.9],[1.6,.45],1),([3.95,.85],[5.15,8.2],[-.45,1.6],-1),([2.4,2.8],[5.75,6.65],[.63,-.52],1)]
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 else:test(sys.argv[1],A if sys.argv[1]=='diagonal' else B,43.5)
