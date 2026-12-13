"""Shared-orientation convex relaxation and independently exact rational dual replay at ALL bearings."""
from go import *
from fractions import Fraction as F
from math import isqrt,ceil
S=10**11;D=10**12
def build(p,R,override=None):
 md=Model(p,R);n=md.n;ui=np.rint(md.U*D).astype('int64');
 if override:
  for k,ij in enumerate(md.ij):
   if tuple(ij) in override:ui[k]=np.rint(np.array(override[tuple(ij)])*D).astype('int64')
 p=md.p;y=[];spec=[];active=[set([0.]) for i in p];ang=np.arctan2(ui[:,1],ui[:,0]);u=ui/D
 for (i,j),phi,uv,norm in zip(md.ij,ang,u,ui):
  v=phi%(np.pi/2);active[i].add(v);active[j].add(v);spec.append((int(i),int(j),int(norm[0]),int(norm[1]),0));y.append((i,j,uv,np.linalg.norm(uv),phi))
 for i in range(n):
  for d in range(2):
   for face in [-1,1]:
    uu=[0,0];uu[d]=D;spec.append((i,-1,*uu,face))
 knots=[np.array(sorted(q)) for q in active];offset=np.r_[0,np.cumsum([len(x) for x in knots])];N=2*n+1+int(offset[-1]);Lidx=2*n
 row=[];col=[];val=[];rhs=[];eqr=[];eqc=[];eqv=[]
 def add(inds,vals):
  row.extend([len(rhs)]*len(inds));col.extend(inds);val.extend(vals)
 for i,j,ix,iy,face in spec:
  uv=np.array([ix,iy])/D;norm=np.linalg.norm(uv);phi=np.arctan2(iy,ix)
  if j>=0:
   add([2*i,2*i+1,2*j,2*j+1],[-uv[0],-uv[1],uv[0],uv[1]])
  else:
   d=int(iy!=0);add([2*i+d],[face])
   if face>0:add([Lidx],[-1])
  for k in ([i,j] if j>=0 else [i]):
   t=knots[k]-phi;h=norm*.5*(abs(np.cos(t))+abs(np.sin(t)))
   add(range(Lidx+1+offset[k],Lidx+1+offset[k+1]),h)
  rhs.append(1e-10)
 for i in range(n):
  ii=list(range(Lidx+1+offset[i],Lidx+1+offset[i+1]));eqc+=ii;eqr += [i]*len(ii)
 A=coo_matrix((val,(row,col)),shape=(len(rhs),N)).tocsr();E=coo_matrix((np.ones(len(eqr)),(eqr,eqc)),shape=(n,N)).tocsr()
 c=np.zeros(N);c[Lidx]=1.;bd=[(0,None)]*N
 return p,spec,A,E,c,bd,n,offset,knots
def optimize(model,drop=(),extras=(),get_primal=False):
 p,spec,A,E,c,bd,n,offset,knots=model
 Lidx=2*n; ix=[i for i,sp in enumerate(spec) if (sp[0],sp[1]) not in drop];cur=[spec[i] for i in ix];B=A[ix];bv=np.full(len(ix),1e-10)
 r=linprog(c,A_ub=B,b_ub=bv,A_eq=E,b_eq=np.ones(n),bounds=bd,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 assert r.success;lam=np.rint(np.maximum(0,-r.ineqlin.marginals)*S).astype('int64');active_rows=[[int(x),*sp] for x,sp in zip(lam,cur) if x]
 # Correction for wall/center non-equilibrium and integerized row multipliers.
 C=[[0,0] for i in range(n)];terms=[[] for i in range(n)];den=0
 for w,i,j,x,y,f in active_rows:
  for k in ([i,j] if j>=0 else [i]):terms[k].append((w,x,y))
  if j>=0:
   C[i][0]-=w*x;C[i][1]-=w*y;C[j][0]+=w*x;C[j][1]+=w*y
  else:
   C[i][int(y!=0)]+=f*w*D
   if f>0:den+=w*D
 den-=sum(min(v,0) for z in C for v in z);assert den>0
 total=F(0);count=0
 for zz in terms:
  if not zz:continue
  # The minimum over ALL orientations of a nonnegative sum of square
  # support radii occurs on an axis direction of a contributing plane.
  # Each sinusoid branch is concave in the interval between consecutive cusps.
  gg=[]
  for _,cx,cy in zz:
   val=sum(w*(abs(cx*x+cy*y)+abs(cx*y-cy*x)) for w,x,y in zz)
   Q=10**16; rad=isqrt((cx*cx+cy*cy)*Q*Q)+1
   gg.append(F(val*Q,2*rad))
  total+=min(gg);count+=1
 cert=total/den;rc=dict(knot_count=int(offset[-1]),n=n,rounded_normals_scale=D,lambda_scale=S,float_relax_L=r.fun,exact_lower_fraction=str(cert),exact_lower=float(cert),active_tiles=count,nonzero_multipliers=len(active_rows),arbitrary_angles=True,unrestricted_centers_inside_box=True,rows=active_rows)
 return (rc,r.x,Lidx,offset,knots,-r.ineqlin.marginals) if get_primal else rc
