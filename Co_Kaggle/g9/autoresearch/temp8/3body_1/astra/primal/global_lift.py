"""Global fixed-bearing square packing by cell selection, contact disjunctions, and an independent continuous lift.
The cover enumeration with q=1 is a global relaxation, not a row or lattice assumption. Never infer continuum
exclusion from a time-limited solve, positive clearance, or chosen cell assignment.
"""
import argparse,json,math,sys,warnings,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy import sparse
from scipy.optimize import milp,linprog,Bounds,LinearConstraint,OptimizeWarning
from cell_geometry import data
warnings.simplefilter('ignore',OptimizeWarning);warnings.filterwarnings('ignore',message='Unrecognized options detected:')
class Matrix:
 def __init__(self):self.I=[];self.J=[];self.V=[];self.u=[]
 def ub(self,k,v,b):
    self.I.extend([len(self.u)]*len(k));self.J.extend(k);self.V.extend(v);self.u.append(b)
 def array(self,m):return sparse.coo_matrix((self.V,(self.I,self.J)),shape=(len(self.u),m)).tocsc()
def generate(L,t,q,phase):
    ij=np.array(data(L,t,t,q,*phase));c=float((1-t*t)/(1+t*t));s=float(2*t/(1+t*t));h=(float(L)-c-s)/2
    ij=np.array(sorted(map(tuple,ij)));P=(ij+np.array(phase)/4)/q
    return ij,P,c,s,h
def outline(P,c,s,h,g,m,X,Y):
    n=len(P)
    for i,(x,y) in enumerate(P):
        for a,b in ((c,s),(-s,c),(-c,-s),(s,-c)):m.ub([X+i,Y+i],[a,b],h-g-a*x-b*y)
def contacts(ij,q):
    lookup={tuple(p):k for k,p in enumerate(ij)}
    for i,(x,y) in enumerate(ij):
        for dx in range(q+1):
            for dy in range(-q,q+1):
                if dx==0 and dy<=0:continue
                j=lookup.get((x+dx,y+dy))
                if j is None:continue
                # A pair with both index differences strictly below q cannot be jointly occupied.
                axes=tuple((a,1 if e>0 else -1) for a,e in enumerate((dx,dy)) if abs(e)==q)
                yield i,j,axes
def fixed_lift(L,t,q,phase,chosen,resolved,guard):
    ij,P,c,s,h=generate(L,t,q,phase);ix=np.array(chosen);P=P[ix]
    N=len(P);A=Matrix();outline(P,c,s,h,guard,A,0,N)
    inv={k:r for r,k in enumerate(ix)}
    for i0,j0,(axis,sign) in resolved:
        i,j=inv[i0],inv[j0]
        # coordinates are fractional offsets from cell centers
        A.ub([axis*N+i,axis*N+j],[sign,-sign],sign*(P[j,axis]-P[i,axis])-1-guard)
    eps=guard; xrad=.5/q-eps
    r=linprog(np.zeros(2*N),A_ub=A.array(2*N),b_ub=np.asarray(A.u),bounds=(-xrad,xrad),
              method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    if not r.success:return None,r.message
    U=P+r.x.reshape(2,-1).T
    X=U[:,0]*c+U[:,1]*s+float(L)/2;Y=-U[:,0]*s+U[:,1]*c+float(L)/2
    return np.c_[X,Y,np.full(N,-2*math.atan(float(t)))],None
def search(L,t,n,q,phase,limit,guard=5e-7,seed=0,maximize=False):
    ij,P,c,s,h=generate(L,t,q,phase);M=len(ij);Z=0;X=M;Y=2*M;A=Matrix()
    pair=list(contacts(ij,q))
    cols=3*M;diag={}
    for i,j,ax in pair:
        if len(ax)==2:diag[(i,j)]=cols;cols+=1
    # At exactly n, each empty cell may choose arbitrary offsets; wall constraints only apply when occupied.
    if not maximize:
        A.ub(list(range(M)),[-1]*M,-n);A.ub(list(range(M)),[1]*M,n)
    for i,(x,y) in enumerate(P):
        for a,b in ((c,s),(-s,c),(-c,-s),(s,-c)):
            excess=max(0.,a*x+b*y+(.5/q)*(abs(a)+abs(b))-h+guard)+1e-9
            A.ub([X+i,Y+i,i],[a,b,excess],h-guard-a*x-b*y+excess)
    big=1/q+guard+1e-7
    for i,j,axs in pair:
       if not axs:A.ub([i,j],[1,1],1);continue
       for z,(axis,sign) in enumerate(axs):
           base=(X,Y)[axis];e=sign*(P[j,axis]-P[i,axis])-1-guard
           ix=[base+i,base+j,i,j];v=[sign,-sign,big,big];bound=e+2*big
           if len(axs)>1:
               k=diag[(i,j)]
               # b=1 -> first axis active, b=0 -> second axis active.
               ix.append(k);v.append(big if z==0 else -big);bound+=big if z==0 else 0
           A.ub(ix,v,bound)
    lo=np.r_[np.zeros(M),np.full(2*M,-.5/q+guard),np.zeros(cols-3*M)]
    hi=np.r_[np.ones(M),np.full(2*M,.5/q-guard),np.ones(cols-3*M)]
    integrality=np.r_[np.ones(M,dtype=int),np.zeros(2*M,dtype=int),np.ones(cols-3*M,dtype=int)]
    cost=np.zeros(cols);cost[:M]=-1 if maximize else 0
    T=time.time();r=milp(cost,integrality=integrality,bounds=Bounds(lo,hi),constraints=LinearConstraint(A.array(cols),-np.inf,A.u),
        options={'time_limit':limit,'threads':1,'random_seed':seed,'mip_feasibility_tolerance':1e-9,'mip_rel_gap':0})
    out=dict(L=str(L),t=str(t),deg=2*math.degrees(math.atan(float(t))),n=n,q=q,phase=phase,guard=guard,geometry='one fixed rational bearing, unrestricted global center cells',
        cells=M,diagonal_choices=len(diag),rows=len(A.u),limit=limit,seconds=time.time()-T,status=r.message)
    out.update(objective='maximize count' if maximize else 'target feasibility',solver_objective=r.fun if r.fun is not None else None,solver_count_dual_bound=(-r.mip_dual_bound if maximize and getattr(r,'mip_dual_bound',None) is not None else None),mip_gap=getattr(r,'mip_gap',None),mip_node_count=getattr(r,'mip_node_count',None))
    if r.x is None:return out,None
    chosen=np.flatnonzero(r.x[:M]>.5);used=set(chosen)
    resolved=[(i,j,(axs[0] if len(axs)==1 or r.x[diag[(i,j)]]>.5 else axs[1])) for i,j,axs in pair if i in used and j in used]
    if not maximize and len(chosen)!=n:raise RuntimeError("integer solver returned the wrong number of selected cells")
    n=len(chosen)
    w,err=fixed_lift(L,t,q,phase,chosen,resolved,guard)
    out.update(selected=len(chosen),feasible_lift=err or 'yes',used_diagonal=sum((i,j) in diag for i,j,ax in resolved),used_axis_contacts=len(resolved))
    if w is None:return out,None
    # Verify midpoints fail to furnish the same result; ensures continuous lift wasn't just a zero work replay.
    Pc=P[chosen];raw=np.c_[Pc[:,0]*c+Pc[:,1]*s+float(L)/2,-Pc[:,0]*s+Pc[:,1]*c+float(L)/2,np.full(n,-2*math.atan(float(t)))]
    from refit import checks
    out['center_only_v20']=checks(raw);out['lifted_v20']=checks(w)
    return out,w
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('L');a.add_argument('t');a.add_argument('n',type=int);a.add_argument('q',type=int);a.add_argument('px',type=int);a.add_argument('py',type=int);a.add_argument('seconds',type=int);a.add_argument('out');a.add_argument('--guard',type=float,default=5e-7);a.add_argument('--maximize',action='store_true');p=a.parse_args()
    o,w=search(F(p.L),F(p.t),p.n,p.q,(p.px,p.py),p.seconds,p.guard,maximize=p.maximize)
    if w is not None:
        np.savetxt(p.out+'.csv',w,delimiter=',',header='x,y,angle',comments='',fmt='%.16g')
    Path(p.out+'.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o))
