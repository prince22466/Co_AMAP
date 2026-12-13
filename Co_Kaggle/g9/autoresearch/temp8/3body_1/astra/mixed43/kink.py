"""Marked, staggered kink-chain packing: choose occupancy and continuous centers together, then LP-refit."""
from pathlib import Path
import math,itertools,sys,time,json,warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from refit import checks
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
PAD=1.5e-6
def half(t):return .5*(np.abs(np.cos(t))+np.abs(np.sin(t)))
def shape(a,b):
 z=np.unique(np.round(np.mod([a,b,a+np.pi/2,b+np.pi/2],np.pi),13));u=np.c_[np.cos(z),np.sin(z)]
 return np.r_[u,-u],np.tile(half(a-z)+half(b-z)+PAD,2)
class A:
 def __init__(self):self.I=[];self.J=[];self.V=[];self.h=[]
 def put(self,ids,val,b):self.I.extend([len(self.h)]*len(ids));self.J.extend(ids);self.V.extend(val);self.h.append(b)
 def array(self,m):return sparse.coo_matrix((self.V,(self.I,self.J)),shape=(len(self.h),m)).tocsc()
def generate(job,phase):
 if job=='control':
    # Two analytic five-square pockets at opposite bearings. ONLY zone windows, row order and angles are given.
    a=math.atan(.5);w=2+1/(math.cos(a)+math.sin(a))+.006;W,H=2*w,w
    words=[[0,0,0,0],[1,-1],[0,0,0,0]]
    coords=[];radii=[]
    for r,word in enumerate(words):
        for j,k in enumerate(word):coords.append([(j+.5)*W/len(word),(r+.5)*H/len(words),a*k]);radii.append([.72,.69])
    return np.array(coords),np.array(radii),W,H,words
 W=H=6.98;a=math.atan(.5);words=[];coords=[];radii=[]
 # Independently staggered sign changes across tracks. Paired sign variables switch nonadjacent domains:
 # enumerate all four combinations, rather than greedily fixing a seam while placing a tile.
 left=-1 if phase&1 else 1;right=-1 if phase&2 else 1
 base=[[0,0,1,1,0,0],[1,1,-1,-1,0,0],[0,1,1,-1,-1,0],[1,1,1,-1,-1,-1,-1],[0,0,-1,-1,1,1],[0,-1,-1,1,1,0],[0,0,0,-1,-1,0]]
 for r,row in enumerate(base):
    word=[z*(left if (r+(j//3))%3==0 else right if (r//2+j//2)%3==1 else 1) for j,z in enumerate(row)]
    words.append(word);th=np.array(word)*a
    # Each marked subchain has a tangent determined by its bearing. Junctions can move in both axes.
    # Integrate the same-tilt segments and put their changes at different tile indices per track.
    chain=[[0.,0.]]
    for A0,B0 in zip(th,th[1:]):
        ang=(A0+B0)/2;v=np.array([np.cos(ang),np.sin(ang)]);U,d=shape(A0,B0)
        step=min(dd/g for dd,g in zip(d,U@v) if g>1e-8)
        chain.append(chain[-1]+step*v)
    path=np.array(chain);path[:,0]+=(W-path[:,0].max())/2;path[:,1]+=(r+.5)*H/7-np.mean(path[:,1])
    for j,k in enumerate(word):coords.append([*path[j],th[j]]);radii.append([.67,.67])
 return np.array(coords),np.array(radii),W,H,words
def solve(job,phase,sec,full=False):
 p,b,W,H,words=generate(job,phase);n=len(p);x=p[:,:2];h=half(p[:,2]);border=np.array([W,H])
 lo=np.maximum(x-b,h[:,None]+PAD);hi=np.minimum(x+b,border-h[:,None]-PAD)
 # If one marked window lies completely beyond a wall, its tile can only be omitted.
 invalid=np.flatnonzero((lo>hi).any(1));lo[invalid]=hi[invalid]=border/2
 Z=2*n;lb=lo.ravel().tolist()+[1. if full else 0.]*n;ub=hi.ravel().tolist()+[1.]*n;integer=[0]*(2*n)+[1]*n
 if full and len(invalid):return {'status':'unfittable marked wall window','invalid':invalid.tolist()},None
 for i in invalid:ub[Z+i]=0
 M=A();pairs=[]
 for i in range(n):
    for j in range(i+1,n):
        U,d=shape(p[i,2],p[j,2]);lower=lo[j]-hi[i];upper=hi[j]-lo[i];t=(lower+upper)/2;r=(upper-lower)/2
        g=U@t-d;rad=np.abs(U)@r
        if np.max(g-rad)>1e-10:continue
        poss=np.flatnonzero(g+rad>=-1e-8)
        if not len(poss):M.put([Z+i,Z+j],[1,1],1);continue
        keep=[]
        for k in poss:
            du=U[poss]-U[k];dv=d[poss]-d[k]
            if np.max(du@t-abs(du)@r-dv)<1e-8:keep.append(k)
        poss=np.array(keep,dtype=int);fac=[]
        for k in poss:
            u=U[k];mm=max(0.,rad[k]-g[k])+1e-7;ix=[2*i,2*i+1,2*j,2*j+1];v=[*u,*(-u)];rhs=-d[k]
            if len(poss)==1:
                if not full:ix+= [Z+i,Z+j];v += [mm,mm];rhs+=2*mm
            else:
                bi=len(lb);lb.append(0);ub.append(1);integer.append(1);fac.append(bi);ix.append(bi);v.append(mm);rhs+=mm
            M.put(ix,v,rhs)
        if fac:M.put([Z+i,Z+j,*fac],[1,1,*[-1]*len(fac)],1)
        pairs.append((i,j,U[poss],d[poss]))
 if job!='control':
    tilted=np.flatnonzero(abs(p[:,2])>.01);M.put((Z+tilted).tolist(),[-1]*len(tilted),-7)
 c=np.zeros(len(lb));c[Z:Z+n]=-1;T=time.time()
 res=milp(c,integrality=integer,bounds=Bounds(lb,ub),constraints=LinearConstraint(M.array(len(c)),-np.inf,M.h),
    options={'time_limit':sec,'threads':1,'mip_feasibility_tolerance':1e-8,'mip_rel_gap':0,'random_seed':17})
 out=dict(job=job,phase=phase,words=words,box=[W,H],marks=n,wall_blocked=invalid.tolist(),rows=len(M.h),binary=sum(integer),
   max_seconds=sec,seconds=round(time.time()-T,3),status=res.message,incumbent=None if res.fun is None else int(round(-res.fun)),
   solver_bound=None if getattr(res,'mip_dual_bound',None) is None else -float(res.mip_dual_bound))
 if res.x is None:return out,None
 sel=np.flatnonzero(res.x[Z:Z+n]>.5);used=set(sel);inv={k:j for j,k in enumerate(sel)};m=len(sel)
 # Hold chosen SAT faces, continuously refit geometry and minimize square side within the original marked windows.
 ctr=res.x[:2*n].reshape(-1,2);B=A()
 for i,j,U,d in pairs:
    if i not in used or j not in used:continue
    k=np.argmax(U@(ctr[j]-ctr[i])-d);u=U[k]
    B.put([2*inv[i],2*inv[i]+1,2*inv[j],2*inv[j]+1],[*u,*(-u)],-d[k])
 for v,i in enumerate(sel):
    for z in range(2):B.put([2*v+z,2*m],[1,-1],-h[i]-PAD)
 c2=np.zeros(2*m+1);c2[-1]=1;limits=[*zip(lo[sel].ravel(),hi[sel].ravel()),(0,max(W,H))]
 rr=linprog(c2,A_ub=B.array(2*m+1),b_ub=B.h,bounds=limits,method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9})
 if not rr.success:out['lift']=rr.message;return out,None
 q=np.c_[rr.x[:2*m].reshape(-1,2),p[sel,2]];v=checks(q)
 out.update(lift='ok',angles={str(z):int((p[sel,2]==z).sum()) for z in sorted(set(p[sel,2]))},v20=v)
 return out,q
if __name__=='__main__':
 job=sys.argv[1];phase=int(sys.argv[2]);sec=float(sys.argv[3]);tag=f'{job}{phase}';r,q=solve(job,phase,sec,job=='control');Path(tag+'.json').write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('words','v20')},flush=True)
 if q is not None:np.savetxt(tag+'.csv',q,delimiter=',',header='x,y,angle',comments='',fmt='%.16g');print(r['v20'],flush=True)
