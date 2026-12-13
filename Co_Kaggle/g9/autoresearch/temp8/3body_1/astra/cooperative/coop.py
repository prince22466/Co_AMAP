"""Simultaneous bounded-center reconfiguration and full-size entrant insertion, with switchable SAT separating faces.
Scale is only a diagnostic if <1. It is not a competition tile or score. Unit candidates always get v20 replay.
"""
from pathlib import Path
import numpy as np,math,itertools,json,sys,time,warnings,csv,os
from scipy import sparse
from scipy.optimize import milp,Bounds,LinearConstraint,linprog
from scipy.spatial import cKDTree
from refit import checks
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
PAD=3e-7
def half(t):return .5*(np.abs(np.cos(t))+np.abs(np.sin(t)))
def files(n,L):
    with open(os.environ.get('TEMP8_BASELINE','../../s13.csv')) as f:p=np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(f) if int(r['n'])==n])
    # Small dilation supplies the exact parser route clearance for baseline comparison even when movement is frozen.
    p[:,:2]*=1+2e-6;ht=half(p[:,2,None]);low=(p[:,:2]-ht).min(0);high=(p[:,:2]+ht).max(0);p[:,:2]+=(L-low-high)/2
    return p
def axes(a,b):
    # Identical SAT normals modulo pi can be collapsed using strict near-equality (roundoff only).
    th=np.array([a,a+np.pi/2,b,b+np.pi/2]);th=np.unique(np.round(np.mod(th,np.pi),13));u=np.c_[np.cos(th),np.sin(th)];u=np.r_[u,-u]
    return u,np.tile(half(a-th),2),np.tile(half(b-th),2)
def placement_starts(p,L,howmany):
    s=np.linspace(.3,L-.3,int(L*7)+1);x,y=np.meshgrid(s,s);grid=np.c_[x.ravel(),y.ravel()];_,neighbors=cKDTree(p[:,:2]).query(grid,k=10);a0=p[:,2]
    # At each location solve for the best allowed side exactly against the ten nearby tiles, then use separation
    # to choose diverse regions. This only ranks starts; the model later imposes constraints on every tile.
    tilted=a0[np.abs(np.sin(2*a0))>.12];theta0=(np.percentile((tilted+np.pi/4)%(np.pi/2)-np.pi/4,50) if len(tilted) else .22)
    sols=[]
    for a in dict.fromkeys([0.,float(theta0),np.pi/4]):
        b=a0[neighbors];th=np.stack([np.broadcast_to(a,b.shape),np.broadcast_to(a+np.pi/2,b.shape),b,b+np.pi/2],axis=2)
        delta=grid[:,None,:]-p[neighbors,:2];d=np.abs(delta[:,:,0,None]*np.cos(th)+delta[:,:,1,None]*np.sin(th))
        g=((d-half(b[:,:,None]-th)-PAD)/half(a-th)).max(2).min(1)
        g=np.minimum(g,(np.minimum(grid,L-grid).min(1)-PAD)/half(a));sols.extend([(float(g[k]),float(grid[k,0]),float(grid[k,1]),float(a)) for k in np.argpartition(g,-min(600,len(g)))[-600:]])
    kept=[]
    for h in sorted(sols,reverse=True):
        if all(np.hypot(h[1]-v[1],h[2]-v[2])>=2.0 for v in kept):
            kept.append(h)
            if len(kept)==howmany:break
    return kept
class Model:
 def __init__(self):self.R=[];self.C=[];self.V=[];self.b=[]
 def put(self,ids,val,b):
    self.R.extend([len(self.b)]*len(ids));self.C.extend(ids);self.V.extend(val);self.b.append(b)
 def mat(self,n):return sparse.coo_matrix((self.V,(self.R,self.C)),shape=(len(self.b),n)).tocsc()
def solve(p,L,site,move,secs,enthalf=.9,minimum=0.15,control=False,full=False):
    _,sx,sy,ent=site;P=np.r_[p,[np.array([sx,sy,ent])]];n=len(P);S=2*n;k=n-1
    rad=move[0]+move[1]*np.exp(-np.sum((P[:,:2]-[sx,sy])**2,1)/(2*2.7**2));rad[-1]=enthalf
    W=half(P[:,2]);W[-1]*=minimum
    l=np.maximum(P[:,:2]-rad[:,None],W[:,None]+PAD);h=np.minimum(P[:,:2]+rad[:,None],L-W[:,None]-PAD)
    if np.any(l>h+1e-10):return dict(status='invalid center box at guard'),None
    l=np.minimum(l,h);A=Model();lo=list(l.ravel())+[1. if full else minimum];hi=list(h.ravel())+[1.]
    integrality=[0]*len(lo)
    for d in range(2):
        A.put([2*k+d,S],[-1,half(ent)],-PAD);A.put([2*k+d,S],[1,half(ent)],L-PAD)
    paircount=0;disjcount=0; modes=[]
    T=time.time()
    for i in range(n-1):
     # Reject wholly separated distant pairs by broad isotropic bounding, conservative for all orientations.
     mx=(l[i]+h[i])/2;rx=(h[i]-l[i])/2
     dist=np.abs((l[i+1:]+h[i+1:])/2-mx)-(h[i+1:]-l[i+1:])/2-rx
     nbr=np.flatnonzero(dist.max(axis=1)<=math.sqrt(2)+PAD+1e-8)+i+1
     for j in nbr:
        u,wa,wb=axes(P[i,2],P[j,2]);wk=wb if j==k else np.zeros(len(u));b=wa+(0 if j==k else wb)+PAD
        low=l[j]-h[i];high=h[j]-l[i];m=(low+high)/2;r=(high-low)/2;du=u@m;dr=np.abs(u)@r
        mint=lo[S];smids=(1+mint)/2;srad=(1-mint)/2
        certain=du-dr-b-wk;possible=du+dr-b-mint*wk
        if certain.max()>=5e-10:continue
        poss=np.flatnonzero(possible>=-5e-9)
        if not len(poss):return dict(status='interval pair individually impossible',pair=[int(i),int(j)]),None
        # Pointwise dominated axes over the entire displacement/size box are unnecessary.
        keep=[]
        for t in poss:
            diff=u[poss]-u[t];dv=wk[poss]-wk[t];dom=diff@m-abs(diff)@r-b[poss]+b[t]-dv*smids-abs(dv)*srad
            if np.max(dom)<1e-8:keep.append(t)
        if not keep:raise ValueError('empty nondominated set')
        poss=np.array(keep,dtype=int);bs=[]
        for t in poss:
            uu=u[t];ids=[2*i,2*i+1,2*j,2*j+1,S];vals=[*uu,*(-uu),wk[t]];rhs=-b[t]
            if len(poss)>1:
                bi=len(lo);lo.append(0);hi.append(1);integrality.append(1)
                # Active when binary selects this SAT face. Biggest shortfall uses unit entrant.
                mm=max(0.,-certain[t])+2e-8;ids.append(bi);vals.append(mm);rhs+=mm;bs.append(bi)
            A.put(ids,vals,rhs)
        if bs:A.put(bs,[-1]*len(bs),-1);disjcount+=bool(bs)
        modes.append([i,int(j),u[poss],wa[poss],wb[poss]]);paircount+=1
    M=A.mat(len(lo));c=np.zeros(len(lo));c[S]=-1. if not full else 0
    res=milp(c,integrality=integrality,bounds=Bounds(lo,hi),constraints=LinearConstraint(M,-np.inf,A.b),
        options={'time_limit':secs,'threads':1,'mip_feasibility_tolerance':1e-8,'mip_rel_gap':0.00002,'random_seed':1})
    out=dict(status=res.message,pair_constraints=paircount,disjunctive_pairs=disjcount,binary_variables=sum(integrality),
        seconds=time.time()-T,best_entrant=float(-res.fun) if res.fun is not None and not full else None,
        solver_ub=float(-res.mip_dual_bound) if getattr(res,'mip_dual_bound',None) is not None and not full else None)
    if res.x is None:return out,None
    v=res.x[:2*n].reshape(-1,2);sz=res.x[S]
    # Select strongest SAT orientations from this integer solution, then independently LP-lift all centers.
    A2=Model();l2=l.ravel();h2=h.ravel()
    for i,j,us,h1,h2v in modes:
        required=h1+(sz if j==k else 1.)*h2v;idx=np.argmax(us@(v[j]-v[i])-required);u=us[idx];A2.put([2*i,2*i+1,2*j,2*j+1],[*u,*(-u)],-required[idx]-PAD)
    l2=np.copy(l2);h2=np.copy(h2);l2[-2:]=np.maximum(l2[-2:],sz*half(ent)+PAD);h2[-2:]=np.minimum(h2[-2:],L-sz*half(ent)-PAD)
    R=linprog(np.zeros(2*n),A_ub=A2.mat(2*n),b_ub=A2.b,bounds=list(zip(l2,h2)),method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9})
    if not R.success and sz<.99999:
        # Keep the reported MIP observation intact. For a diagnostic fractional tile only, try one
        # tiny downshift to clear the solver's feasibility tolerance; never use this to certify a unit tile.
        sz=max(0.,sz-2e-6); B=Model()
        for ii,jj,u0,hh0,hh1 in modes:
            req=hh0+(sz if jj==k else 1.)*hh1;ix=np.argmax(u0@(v[jj]-v[ii])-req);uu=u0[ix]
            B.put([2*ii,2*ii+1,2*jj,2*jj+1],[*uu,*(-uu)],-req[ix]-PAD+2e-8)
        l2[-2:]=np.maximum(l[-1],sz*half(ent)+PAD);h2[-2:]=np.minimum(h[-1],L-sz*half(ent)-PAD)
        R=linprog(np.zeros(2*n),A_ub=B.mat(2*n),b_ub=B.b,bounds=list(zip(l2,h2)),method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-8})
    if not R.success:out['lift_status']=R.message;return out,None
    v=R.x.reshape(-1,2);out.update(lift_status='ok',lifted_entrant=float(sz),incumbents_moved_gt_001=int((np.linalg.norm(v[:-1]-p[:,:2],axis=1)>.01).sum()))
    result=np.c_[v,P[:,2]]
    I,J=np.triu_indices(n,1);ai=P[I,2];aj=P[J,2]
    arms=np.stack([ai,ai+np.pi/2,aj,aj+np.pi/2],1);d=v[J]-v[I]
    sizes=np.ones(n);sizes[-1]=sz
    free=(abs(d[:,0,None]*np.cos(arms)+d[:,1,None]*np.sin(arms))-sizes[I,None]*half(ai[:,None]-arms)-sizes[J,None]*half(aj[:,None]-arms)).max(1)
    wall=np.minimum(v,L-v).min(1)-sizes*half(P[:,2]);out.update(
        numeric_all_pairs_min_gap=float(free.min()),numeric_all_walls_min_gap=float(wall.min()),
        max_incumbent_center_motion_linf=float(abs(v[:-1]-p[:,:2]).max()))
    if min(free.min(),wall.min())< -1e-8:
        out['lift_status']='independent all-pairs/walls check failed';return out,None
    if sz>=1-1e-8:
       ck=checks(result);out['v20']=ck
       if all(z['side'] and float(z['side'])<=L for z in ck.values()):return out,result
    return out,None
def control():
    L=2.7086;c=L/2;d=.73
    p=np.array([[c+i*d,c+j*d,0.] for i,j in itertools.product((-1,1),repeat=2)]);site=(.0,c,c,np.pi/4)
    out={}
    for name,r in [('frozen',(0.,0.)),('mobile',(.16,0.))]:
        row,w=solve(p,L,site,r,8,L/2,.10,True);out[name]=row
        if w is not None:np.savetxt('control_layout.csv',w,delimiter=',',header='x,y,angle',comments='',fmt='%.16g')
    if not(out['frozen']['best_entrant']<.99 and out['mobile'].get('v20')):raise ValueError(out)
    Path('control.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':control()
