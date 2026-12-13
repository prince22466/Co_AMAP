from go import *
from scipy.optimize import minimize
from refit import refit
import ctypes as C
from decimal import Decimal as DD
from mpmath import iv
def polish(q,H,lib):
 q=align(q);q[:,:2]-=length(q)/2;best=[];lim=length(q)
 for t,L in enumerate([lim-.035,H,H-.001]):
  def f(x):
   p=np.ascontiguousarray(x.reshape(-1,3));g=np.zeros_like(p);st=np.zeros(2);T=C.POINTER(C.c_double);v=lib.loss(len(p),p.ctypes.data_as(T),L,t%2,g.ctypes.data_as(T),st.ctypes.data_as(T));return v,g.ravel()
  sol=minimize(f,q.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':600,'maxfun':600,'maxls':24,'ftol':1e-16,'gtol':3e-9});q=sol.x.reshape(-1,3);r=refit(align(q),lim+.25,.65,clearance=1.5e-7)
  if r:
   b=serialize(r[1]);ck=verify(b,len(q));assert all(t['reason']=='ok' for t in ck.values());best.append((length(r[1]),b,ck))
 return min(best,key=lambda r:r[0])
def certify(path,all_v20=True):
 # Exact-integer center/axis/support arithmetic with interval trigonometry
 # on decimal poses; separate all pair trajectories under linear pose interpolation.
 x=np.load(path);P=x['poses'];G=x['walls'];n=P.shape[1];Q=10**12;iv.dps=44
 def rnd(a):return int(round(DD(format(float(a),'.17g'))*Q))
 Z=np.array([[[rnd(x) for x in t] for t in p] for p in P],dtype=np.int64);WW=[[rnd(x) for x in w] for w in G];c={}
 for p in P:
  for t in p[:,2]:
   if t in c:continue
   a=iv.mpf(format(float(t),'.17g'));u=iv.cos(a);v=iv.sin(a);s=int(round(float(u.mid)*Q));l=int(round(float(v.mid)*Q));assert u*Q<s+2 and u*Q>s-2 and v*Q<l+2 and v*Q>l-2;c[t]=(s,l)
 def sh(t,x,y):
  a,b=c[t];return abs(x*a+y*b)+abs(-x*b+y*a)+4*(abs(x)+abs(y))
 # scaled comparisons share denominator 2*Q^2. curvature coefficient = 0.354 upper.
 def fudge(d):return (708*(Q+4)*(d+2)**2+1000*Q-1)//(1000*Q)
 rows=[]
 for t,(a,b) in enumerate(zip(P,P[1:])):
  za,zb=Z[t],Z[t+1];dt=[abs(int(v)) for v in zb[:,2]-za[:,2]];minv=10**40;minw=10**40;near=0;far=0
  for i in range(n):
   for j in (0,1):
    for q,z,wd,extra in [(a,za,WW[t],0),(b,zb,WW[t+1],fudge(dt[i]))]:
     g=Q*(wd[j]-2*abs(int(z[i,j]))-3)-sh(q[i,2],(j==0)*Q,(j==1)*Q)-extra;minw=min(minw,g)
  for i in range(n):
   jx=np.arange(i);aa=za[i,:2]-za[:i,:2];bb=zb[i,:2]-zb[:i,:2];stable=np.maximum(np.minimum(aa,bb),np.minimum(-aa,-bb));skip=stable.max(1)>1414213562378;far+=int(skip.sum());js=np.flatnonzero(~skip)
   for j in js:
    near+=1;xx,yy=map(int,aa[j]);x1,y1=map(int,bb[j]);best=-10**40
    for theta in [a[i,2],a[j,2]]:
     cx,cy=c[theta]
     for xv,yv in [(cx,cy),(-cy,cx)]:
      sign=1 if xv*xx+yv*yy>=0 else -1;xv*=sign;yv*=sign;err=4*(abs(xv)+abs(yv))
      g0=2*(xv*xx+yv*yy)-err-sh(a[i,2],xv,yv)-sh(a[j,2],xv,yv)
      g1=2*(xv*x1+yv*y1)-err-sh(b[i,2],xv,yv)-sh(b[j,2],xv,yv)-fudge(dt[i])-fudge(dt[j]);best=max(best,min(g0,g1))
    minv=min(minv,best)
  assert minv>0 and minw>0,(t,minv,minw)
  ck=verify(serialize(b),n) if all_v20 else {};assert all(x['reason']=='ok' for x in ck.values())
  rows.append(dict(t=t,far_pairs_separated_by_axial_sweep=far,remaining_pairs_conservatively_certified=near,minimum_swept_pair_margin=float(minv/(2*Q*Q)),minimum_swept_boundary_margin=float(minw/(2*Q*Q)),v20_for_snapshot=ck))
 return rows
def check(src,out):
 z=json.loads((out/'plan.json').read_text());rr=[json.loads((out/f'arm_{k}.json').read_text()) for k in [0,1]];goal=z['explicit_strict_s13'];T=C.POINTER(C.c_double);lib=C.CDLL(str((out/'kernel.so').resolve()));lib.loss.argtypes=[C.c_int,T,C.c_double,C.c_int,T,T];lib.loss.restype=C.c_double
 # One best returned rectangle schedule and its identical square control. In a separate
 # like-for-like comparison also retain each arm's raw best (before the optional restage).
 j=rr[1]['best'][1];outcome={}
 for k in (0,1):
  p=read(out/f'endpoint_{k}_{j}.csv',[303])[303];sc,bb,ck=polish(p,goal,lib);(out/f'polished_{k}.csv').write_bytes(bb);outcome[k]=dict(tape=j,side=sc,compared_to=float(z['incumbent']['decimal']['side']),v20=ck,sha=hashlib.sha256(bb).hexdigest())
 (out/'polish.json').write_text(json.dumps(outcome,indent=2))
 cert=[certify(out/f'path_{k}.npz') for k in (0,1)];cmp=[]
 allc={}
 for path in sorted(out.glob('swept_*.npz')):
  cs=certify(path,False);allc[path.name]=dict(segments=len(cs),min_interior_margin=min(c['minimum_swept_pair_margin'] for c in cs),min_wall_margin=min(c['minimum_swept_boundary_margin'] for c in cs))
 for a,b in zip(rr[0]['rows'],rr[1]['rows']):
  if not b['completed']:continue
  A=set(map(tuple,a['born_pairs']));B=set(map(tuple,b['born_pairs']));cmp.append(dict(i=b['i'],born_only_in_rectangle=len(B-A),born_only_in_square=len(A-B),shared_new=len(A&B),side_rect_minus_square=b['actual_v20_side']-a['actual_v20_side']))
 (out/'checks.json').write_text(json.dumps(dict(swept_best_per_arm=cert,all_saved_full_paths=allc,matched_contact_changes=cmp,postfit='Three LP-polished independent endpoints; soft optimization is not a certified path.'),indent=2))
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
