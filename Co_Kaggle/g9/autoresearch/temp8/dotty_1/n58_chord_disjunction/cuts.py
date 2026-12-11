"""Dynamic flat-chord overdepth cuts and true SAT disjunctions near exact n56."""
import argparse, csv, hashlib, io, itertools, json, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from autoresearch.common.geometry import bounds,groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,routes,wrap
from autoresearch.temp8.dotty_1.n115_material_transport.transport import gaps as local_gaps
WIDS=(7.99995,7.980)
RHO=.88
MIN_ROUNDS=5
SOLVER_SECONDS=2.8
GUARD=3e-8
N=56
SEEDS=('carry/best56_critical.csv','probe/best56_transport.csv')
def inp(path):
    [(n,q)]=list(groups(path));assert n==N
    p=np.asarray(q,float);p[:,2]=wrap(p[:,2])
    a,b,c,d=bounds(p);p[:,:2]-=[(a+c)/2,(b+d)/2]
    control=routes(n,q);assert all(t['side']for t in control.values())
    return q,p,control
def half_angle(t):
    return .5*(np.cos(t)-abs(np.sin(t)))
def raw_cuts(t,a):
    h=half_angle(t[:,2])
    y=t[:,a]
    knots=np.sort(np.r_[y-h,y+h])
    S={}
    for s in np.unique(np.r_[knots,(knots[:-1]+knots[1:])*.5]):
        g=tuple(map(int,np.flatnonzero((y-h<=s+2e-10)&(y+h>=s-2e-10))))
        if len(g)>=8:
            sub=list(itertools.combinations(g,8))
            if len(sub)>96:
                sub=list(itertools.islice(sub,0,len(sub),max(1,len(sub)//96)))
            for p in sub:
                x=np.array(p)
                z=float(min(y[x]+h[x])-max(y[x]-h[x]))
                if z>-2e-9:S[p]=max(z,S.get(p,-np.inf))
    return S
def core_def(x,a):
    h=half_angle(x[:,2]);y=x[:,a]
    T=np.sort(np.r_[y-h,y+h])
    K=np.unique(np.r_[T,(T[:-1]+T[1:])*.5])
    return int(np.max(np.sum((y-h<=K[:,None]+2e-10)&(y+h>=K[:,None]-2e-10),axis=1)))
def motion_bound(P):
    h=half_angle(P[:,2]);out=[]
    for a in range(2):
        for S,Z in raw_cuts(P,a).items():
            K=np.array(S);v=P[K,a]
            M=h[K,None]+h[None,K]-abs(v[:,None]-v[None,:])
            np.fill_diagonal(M,np.inf)
            out.append(dict(axis=a,labels=S,rho_at_fixed_bearings=.5*float(M.min()),intersection=Z))
    return sorted(out,key=lambda r:-r['rho_at_fixed_bearings'])
def angle_pivot(p):
    q=p.copy()
    has=np.zeros((N,2))
    for k in (0,1):
        for S,v in raw_cuts(p,k).items():
            has[list(S),k]+=1+max(0.,v)
    choose=has.sum(axis=1)>0
    d=np.sign(np.sum(np.sign(q[:,:2])*has,axis=1))
    d[d==0]=1.
    z=np.clip(.108+.014*has.sum(axis=1),.108,.225)
    q[choose,2]=wrap(q[choose,2]+z[choose]*d[choose])
    return q
class Model:
    def __init__(self,P,L):
        self.q=P;self.L=L
        self.n=len(P);n=self.n
        self.h=half_angle(P[:,2])
        self.base=P[:,:2].ravel()
        wh=np.repeat((np.cos(P[:,2])+abs(np.sin(P[:,2])))*.5,2)
        self.lo=np.maximum(self.base-RHO,wh-L*.5+GUARD)
        self.hi=np.minimum(self.base+RHO,L*.5-wh-GUARD)
        assert np.all(self.lo<self.hi)
        self.lb=list(self.lo)+[0.]+[0.]*(2*n)
        self.ub=list(self.hi)+[RHO]+[RHO]*(2*n)
        self.intg=[0]*(4*n+1)
        self.c=[0.]*(2*n)+[1.]+[.0009]*(2*n)
        self.rows=[];self.yl={};self.pairs={};self.flat={}
        for i in range(2*n):
            self.row({i:1.,n*2:-1.},-np.inf,self.base[i])
            self.row({i:-1.,n*2:-1.},-np.inf,-self.base[i])
            self.row({i:1.,n*2+1+i:-1.},-np.inf,self.base[i])
            self.row({i:-1.,n*2+1+i:-1.},-np.inf,-self.base[i])
    def row(self,A,lo,hi):self.rows.append((A,lo,hi))
    def imply(self,A,B):
        mn=sum(v*(self.lo[i]if v>=0 else self.hi[i])for i,v in A.items())
        mx=sum(v*(self.hi[i]if v>=0 else self.lo[i])for i,v in A.items())
        if mx<B-1e-10:return -1
        if mn>=B:return -2
        k=len(self.lb);self.lb.append(0.);self.ub.append(1.);self.intg.append(1);self.c.append(0.)
        m=B-mn+1e-8
        self.row(dict(A,**{})|{k:-m},B-m,np.inf)
        return k
    def disjunction(self,sel):
        if -2 in sel:return
        self.row({k:1. for k in sel if k>=0},1.,np.inf)
    def chord(self,S,a):
        key=(S,a)
        if key in self.flat:return False
        self.flat[key]=True
        U=[]
        for i in S:
            for j in S:
                if i==j:continue
                k=(i,j,a)
                if k not in self.yl:
                    self.yl[k]=self.imply({i*2+a:1.,j*2+a:-1.},self.h[i]+self.h[j]-1e-9)
                U.append(self.yl[k])
        self.disjunction(U)
        return True
    def pair(self,i,j):
        if (i,j)in self.pairs:return False
        self.pairs[(i,j)]=True
        a,b=self.q[[i,j],2]
        Sup=.5*(1+abs(np.sin(a-b))+abs(np.cos(a-b)))+GUARD
        U=[];Q=[]
        for t in (a,b):
            for d in (t,t+math.pi/2):
                u=np.array([math.cos(d),math.sin(d)])
                for s in (1.,-1.):
                    v=s*u
                    if any(np.linalg.norm(z-v)<1e-12 for z in Q):continue
                    Q.append(v)
                    A={2*i:-v[0],2*i+1:-v[1],2*j:v[0],2*j+1:v[1]}
                    U.append(self.imply(A,Sup))
        self.disjunction(U);return True
    def solve(self):
        a,b,z=[],[],[];u,v=[],[]
        for k,(A,l,h)in enumerate(self.rows):
            u.append(l);v.append(h)
            for i,t in A.items():
                a.append(k);b.append(i);z.append(t)
        A=coo_matrix((z,(a,b)),shape=(len(self.rows),len(self.lb))).tocsc()
        m=milp(self.c,bounds=Bounds(self.lb,self.ub),integrality=self.intg,
               constraints=LinearConstraint(A,u,v),options={'time_limit':SOLVER_SECONDS,'mip_rel_gap':0.,'threads':1})
        r=dict(status=int(m.status),message=m.message,n_rows=len(u),binaries=int(sum(self.intg)),
               pair_cuts=len(self.pairs),chord_cuts=len(self.flat),
               nodes=None if not hasattr(m,'mip_node_count')or m.mip_node_count is None else int(m.mip_node_count),
               milp_lower=None if not hasattr(m,'mip_dual_bound')or m.mip_dual_bound is None else float(m.mip_dual_bound),
               milp_incumbent=None if m.fun is None else float(m.fun))
        if m.x is None:return None,r
        q=self.q.copy();q[:,:2]=m.x[:2*self.n].reshape((-1,2))
        return q,r
def summarize(q,P):
    _,g=local_gaps(q);y=np.maximum(g,0.)
    return dict(max_move=float(np.max(abs(q[:,:2]-P[:,:2]))),peak=float(np.max(y,initial=0.)),square_sum=float(y@y),
                overlap_pairs=int(np.count_nonzero(g>GUARD)),depth_x=core_def(q,0),depth_y=core_def(q,1))
def job(row):
    ix,W,P,mode=row
    M=Model(P,W)
    # Centered input candidates are physically legal at side just above 8;
    # enforce well-loaded actual nearby supports at the tighter side.
    pair0,g=local_gaps(P)
    for (i,j),v in zip(pair0,g,strict=True):
        if v>-.025:M.pair(int(i),int(j))
    trace=[];q=P.copy();candidates=[]
    for k in range(MIN_ROUNDS):
        before=[]
        if mode:
            for a in (0,1):
                d=raw_cuts(q,a)
                for S in sorted(d,key=lambda s:(-d[s],s)):
                    if M.chord(S,a):before.append([a,*S])
                    if len(before)>=12:break
        z,r=M.solve()
        r['added_depth_sets']=before
        if z is None:trace.append(r);break
        S=summarize(z,P);r.update(geometry=S)
        candidates.append((z,S));trace.append(r)
        if S['peak']<1e-8 and max(S['depth_x'],S['depth_y'])<8:break
        p,g=local_gaps(z)
        added=0
        for (i,j),ov in sorted(zip(p,g),key=lambda q:-q[1]):
            if ov<5e-8: break
            if M.pair(int(i),int(j)):added+=1
            if added>=36:break
        r['new_sat_cuts']=added
        q=z
        if not added and not (mode and sum(core_def(q,a)>=8 for a in (0,1))):break
    meta=dict(seed=ix,width=W,arm=('flat_chord_cuts'if mode else 'sat_only'),trace=trace,original=summarize(P,P))
    if candidates:
        best,stat=min(candidates,key=lambda x:(x[1]['peak'],x[1]['square_sum']))
        meta['best_geometry']=stat
        return meta,best
    return meta,None
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed_root',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(exist_ok=True,parents=True)
    spec=dict(first_count=56,goal_count=58,widths=WIDS,radius_components=RHO,max_rounds=MIN_ROUNDS,seconds_per_MILP=SOLVER_SECONDS,
              fixed_bearings=True,advance_gate='exact new n56 <8 and all four parser routes; no automatic n58 transfer',cores=2)
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    A=[];fixtures={}
    for i,k in enumerate(SEEDS):
        raw,p,diag=inp(z.seed_root/k);A.append(p);fixtures[k]=dict(exact=diag,bounds=motion_bound(p))
    A.append(angle_pivot(A[0]))
    J=[(i,w,p,mode)for i,p in enumerate(A)for w in WIDS for mode in (0,1)]
    with ProcessPoolExecutor(max_workers=2)as pool:R=list(pool.map(job,J))
    d=dict(spec=spec,fixtures=fixtures,modes={},runs=[])
    for i,p in enumerate(A):d['modes'][i]=dict(fixed_bearing_min_deg=float(np.rad2deg(min(p[:,2]))),core_motion_bounds=motion_bound(p))
    for r,q in R:
        if q is not None and r['best_geometry']['peak']<1e-7:
            W=r['width'];c=exact(q+[W/2,W/2,0.],W,D,f'{r["seed"]}_{W}_{r["arm"]}')
            r['candidate']=c;r['goal_pass']=bool(c['side']is not None and c['side']<8. and c['n']==N)
        else:r['goal_pass']=False
        d['runs'].append(r)
    (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
