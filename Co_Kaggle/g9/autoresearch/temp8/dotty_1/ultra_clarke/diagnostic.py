"""One-step all-face sensitivity, finite Taylor convex hull and independent lower dual."""
from __future__ import annotations
import argparse, csv, hashlib, io, itertools, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from autoresearch.common.geometry import groups,save_candidates,grid_side
from autoresearch.common.score_official import verify
from ..frontier_budget import lift

BASE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
V20='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
CASES=(37,52,148,171)
RADII=(1e-4,1e-3,.008)
BRANCHES=('base','hull_branch')
FRACTIONS=(.25,.5,1.)
C=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
EPS=3e-11
MIN_MATERIAL=5e-4

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def perp(v):return np.stack((-v[...,1],v[...,0]),axis=-1)

def orientations(q):
    u=np.c_[np.cos(q[:,2]),np.sin(q[:,2])]
    return u,perp(u)

def shapes(q):
    u,v=orientations(q)
    return u[:,None,:]*C[None,:,0,None]+v[:,None,:]*C[None,:,1,None]

def points(q):return q[:,None,:2]+shapes(q)

def center(q):
    p=points(q).reshape(-1,2)
    lo=p.min(0);hi=p.max(0)
    z=q.copy();z[:,:2]-=.5*(lo+hi)
    return z,float(np.max(hi-lo))

def coeffs(p):
    u,v=orientations(p);V=shapes(p)
    walls=[]
    for i in range(len(p)):
        for ax,s in itertools.product((0,1),(-1,1)):
            for h in V[i]:
                # g=L/2−sign*vertex, with c and theta updates
                f=np.zeros(4);f[ax]=-s;f[2]=-s*perp(h)[ax];f[3]=.5
                walls.append((i,ax,s,h,f))
    pairs=[]
    for i,j in cKDTree(p[:,:2]).query_pairs(1.48,output_type='ndarray'):
        A=[]
        for a,b,tag in [(i,j,'i'),(j,i,'j')]:
            d=p[b,:2]-p[a,:2]
            for z,w in enumerate((u[a],v[a])):
                for s in (-1,1):
                    n=s*w
                    y=d[None,:]+V[b]
                    g=y@n-.5
                    f=np.c_[np.repeat((-n[None,:]),4,axis=0),y@perp(n),
                            np.repeat(n[None,:],4,axis=0),perp(V[b])@n]
                    if a!=i:f=np.c_[f[:,3:],f[:,:3]]
                    A.append((tag,z,s,g,f))
        pairs.append((int(i),int(j),A))
    return walls,pairs

class Rows:
    def __init__(self,n):
        self.n=n;self.lo=[-1.]*n;self.hi=[1.]*n
        self.lo[-1]=-4.;self.hi[-1]=1.
        self.A=[[],[],[],[]];self.E=[[],[],[],[]]
    def var(self,k,lo,hi):
        p=len(self.lo);self.lo.extend([lo]*k);self.hi.extend([hi]*k)
        return tuple(range(p,p+k))
    def row(self,cc,vals,rhs,eq=False):
        R=self.E if eq else self.A
        r=len(R[3]);R[3].append(float(rhs))
        for c,v in zip(cc,vals):
            if v:
                R[0].append(r);R[1].append(c);R[2].append(float(v))
    def make(self):
        def mat(R):
            a,b,c,d=R
            return coo_matrix((c,(a,b)),shape=(len(d),len(self.lo))).tocsr(), np.asarray(d)
        A,b=mat(self.A);E,f=mat(self.E)
        c=np.zeros(len(self.lo));c[self.n-1]=1.
        return A,b,E,f,c,np.asarray(self.lo),np.asarray(self.hi)

def norm_bound(p,i,j,r):
    # Taylor remainder for n_i·d + n_i·v_j, separating theta_i
    # and relative theta_j-theta_i. c inf-radius r, theta radius r.
    return (.5*np.linalg.norm(p[j,:2]-p[i,:2])+3*math.sqrt(2.))*r*r+EPS

def guard_upper(p,i,j,face,r):
    tag,z,s,g,F=face
    a,b=(i,j) if tag=='i' else (j,i)
    n=-F[0,:2] if a==i else F[0,:2]
    d=p[b,:2]-p[a,:2]
    proj=n@d;vertex=g+.5-proj
    # n(theta)·d has second derivative -n(theta)·d. Cross centre/
    # angle is bilinear to first order. Vertex term uses relative angle.
    return (.5*max(0.,-proj+r*np.linalg.norm(d))+2*(sum(abs(n))+math.sqrt(2.)*r)
            +2*np.maximum(0.,-vertex+2*r*math.sqrt(.5)))*r*r+EPS

def specification(p,L,r,cc,tight=False):
    W,P=cc;PW=[]
    for i,axis,s,h,f in W:
        g=L*.5-s*(p[i,axis]+h[axis])
        curvature=(max(0.,s*h[axis]+r*math.sqrt(.5)) if tight else math.sqrt(.5))
        a=(g+.5*curvature*r*r+EPS)/r
        PW.append(((3*i,3*i+1,3*i+2,3*len(p)),f,a))
    D=[]
    for i,j,faces in P:
        d=norm_bound(p,i,j,r)
        # Keep all branches that could be viable anywhere in the guarded box.
        # If at least one signed face is uniformly legal, omit this pair.
        if any(np.all(g-r*np.sum(abs(F),axis=1)-d>0) for z,a,k,g,F in faces):
            continue
        Q=[x for x in faces if np.all(x[3]+r*np.sum(abs(x[4]),axis=1)+(guard_upper(p,i,j,x,r) if tight else d)>=0)]
        assert Q,(i,j,p[i],p[j],max(min(g) for z,a,k,g,F in faces))
        assert max(min(g) for z,a,k,g,F in Q)>-EPS,(i,j)
        D.append((i,j,Q,d))
    return PW,D

def matrix(p,sp,r,branch=None,tight=False):
    W,P=sp;n=len(p)
    M=Rows(3*n+1)
    for ids,f,b in W:M.row(ids,-f,b)
    legal=[]
    for k,(i,j,FACES,guard) in enumerate(P):
        ids=tuple(range(3*i,3*i+3))+tuple(range(3*j,3*j+3))
        winner=max(range(len(FACES)),key=lambda a:min(FACES[a][3]))
        if branch is not None or len(FACES)==1:
            a=winner if branch is None else branch[k]
            _,_,_,g,F=FACES[a]
            U=guard_upper(p,i,j,FACES[a],r) if tight else guard
            for f,b in zip(F,(g+U)/r):M.row(ids,-f,b)
        else:
            la=M.var(len(FACES),0.,1.)
            Z=[M.var(6,-1.,1.) for a in range(len(FACES))]
            M.row(la,np.ones(len(la)),1.,eq=True)
            for d,c in enumerate(ids):
                M.row((c,)+tuple(w[d] for w in Z),[1.]+[-1.]*len(la),0.,eq=True)
            for h,(a,w) in enumerate(zip(la,Z)):
                for z in w:
                    M.row((z,a),(1.,-1.),0.)
                    M.row((z,a),(-1.,-1.),0.)
                _,_,_,g,F=FACES[h]
                U=guard_upper(p,i,j,FACES[h],r) if tight else guard
                for f,b in zip(F,(g+U)/r):M.row(w+(a,),np.r_[-f,-b],0.)
            legal.append((la,winner))
    A,b,E,e,c,lo,hi=M.make()
    x=np.zeros(len(c))
    for ids,k in legal:x[ids[k]]=1.
    return A,b,E,e,c,lo,hi,x,legal

def primal_dual(B,method='highs-ds',dump=None):
    A,b,E,e,c,l,u,p0,lab=B
    z0=max(np.max(A@p0-b,initial=0),np.max(abs(E@p0-e),initial=0))
    O=linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=e,bounds=list(zip(l,u)),
              method=method,options={'presolve':False,'dual_feasibility_tolerance':1e-9,
                                     'primal_feasibility_tolerance':1e-9})
    if not O.success or not hasattr(O.ineqlin,'marginals'):
        return None,dict(status=int(O.status),message=O.message,explicit_origin_residual=float(z0))
    x=O.x
    mu=np.minimum(O.ineqlin.marginals,0.);nu=O.eqlin.marginals
    err=c-A.T@mu-E.T@nu
    # Independently evaluate weak duality using bounded stationarity residual,
    # regardless of solver objective/status or exact strong duality.
    lower=math.fsum([*(float(bi*mi) for bi,mi in zip(b,mu)),
                     *(float(ei*ni) for ei,ni in zip(e,nu)),
                     *(float(zi*(li if zi>=0 else ui)) for zi,li,ui in zip(err,l,u))])
    # Guard for numerical calculation of the algebraic weak dual.
    # This is checked float algebra, not exact rational proof.
    rounding=5e-12*(1+math.fsum(abs(mi*bi) for mi,bi in zip(mu,b))+
                    math.fsum(abs(ni*ei) for ni,ei in zip(nu,e))+
                    math.fsum(abs(ai*mi) for i in range(A.shape[0])
                          for ai,mi in zip(A.data[A.indptr[i]:A.indptr[i+1]],itertools.repeat(mu[i])))+
                    math.fsum(abs(ai*mi) for i in range(E.shape[0])
                          for ai,mi in zip(E.data[E.indptr[i]:E.indptr[i+1]],itertools.repeat(nu[i]))))
    resid=max(np.max(A@x-b,initial=0),np.max(abs(E@x-e),initial=0),np.max(x-u,initial=0),np.max(l-x,initial=0))
    frac=sum(max(x[list(ids)])<1.-1e-6 for ids,_ in lab)
    P=dict(status=int(O.status),rows=[A.shape[0],E.shape[0]],cols=A.shape[1],primal=float(c@x),
           guard_dual_lower=float(lower-rounding),primal_minus_lower=float(c@x-lower+rounding),
           stationarity_l1=float(abs(err).sum()),primal_residual=float(resid),explicit_origin_residual=float(z0),
           fractional_pair_count=int(frac),ambiguous_pair_count=len(lab),dual_rounding_guard=float(rounding),
           iterations=int(O.nit),solver=method,presolve=False)
    if dump is not None:
        np.savez_compressed(dump, Ap=A.indptr, Ai=A.indices, Av=A.data, Ep=E.indptr, Ei=E.indices, Ev=E.data,
                            b=b,e=e,c=c,l=l,u=u,mu=mu,nu=nu,x=x,x0=p0)
    return x,P

def branch_ids(sp,x=None,r=1.):
    res=[]
    for i,j,a,d in sp[1]:
        ids=tuple(range(3*i,3*i+3))+tuple(range(3*j,3*j+3))
        z=x[list(ids)] if x is not None else np.zeros(6)
        k=max(range(len(a)),key=lambda k:min(a[k][3]+r*a[k][4]@z))
        res.append(k)
    return res

def margins(q):
    i,j=np.triu_indices(len(q),1)
    a=q[i,2];b=q[j,2]
    d=q[j,:2]-q[i,:2]
    z=np.stack([a,a+math.pi/2,b,b+math.pi/2],axis=1)
    V=np.stack([np.cos(z),np.sin(z)],axis=2)
    f=np.max(abs(np.einsum('nk,nak->na',d,V)),axis=1)
    h=.5*(1+abs(np.sin(a-b))+abs(np.cos(a-b)))
    return i,j,f,h


def intersection(A,B):
    p=[tuple(x) for x in A]
    for i,w in enumerate(B):
        if not p:return 0.
        v=B[(i+1)%4]
        ex,ey=v-w;wx,wy=w
        q=p[-1]; g=ex*(q[1]-wy)-ey*(q[0]-wx)
        a=[]
        for t in p:
            h=ex*(t[1]-wy)-ey*(t[0]-wx)
            if (g>0)!=(h>0):
                r=g/(g-h);a.append((q[0]+r*(t[0]-q[0]),q[1]+r*(t[1]-q[1])))
            if h>0:a.append(t)
            q,g=t,h
        p=a
    return .5*abs(sum(u[0]*v[1]-u[1]*v[0] for u,v in zip(p,p[1:]+p[:1])))

def physical(q):
    q=q.copy()
    i,j,f,h=margins(q)
    assert min(f)>1e-8
    # Single measured uniform clearance adjustment, not a local fitter.
    req=max(1.,float(np.max((h+3.e-9)/f)))
    q[:,:2]*=req
    q,L=center(q)
    BB=points(q)
    near=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray')
    peak=max((intersection(BB[i],BB[j]) for i,j in near),default=0.)
    I,J,F,H=margins(q)
    return q,dict(width=L,needed_uniform_expansion=req,minimum_full_sat_gap=float(min(F-H)),
                  independent_polygon_overlap_max=float(peak),candidate_pairs_checked=int(len(F)),
                  polygon_pairs_checked=int(len(near)),wall_slack=float(L*.5-np.max(abs(BB))))

def routes_csv(path):
    [(n,data)]=list(groups(path));d={'decimal':data,'python':[[repr(float(x)) for x in r] for r in data]}
    for mode in (None,'round_trip'):
        s=pd.read_csv(path,float_precision=mode).to_csv(index=False);D=pd.read_csv(io.StringIO(s),dtype=str)
        d['pandas_'+str(mode)] = list(map(tuple,D[['x','y','angle']].to_numpy()))
    return dict((k,verify((n,v))) for k,v in d.items())

def saved(q,path):
    save_candidates(path,{len(q):[tuple(repr(float(t)) for t in s) for s in q]})
    R=routes_csv(path)
    if any(v[2] is None for v in R.values()):return dict(file=path.name,accepted=False,routes=R)
    return dict(file=path.name,accepted=True,sha=sha(path),routes=R,verified_width=max(float(v[2]) for v in R.values()))

def model_control():
    t=.65;g=1/(math.sin(t)+math.cos(t));L=2+g+1e-7
    a=L*.5-.5
    p=np.asarray([[a,a,0.],[-a,a,0.],[a,-a,0.],[-a,-a,0.],[0.,0.,t]])
    return p,-(math.cos(t)-math.sin(t))*g*g

def matrix_check(p,L):
    _,pairs=coeffs(p);rng=np.random.default_rng(7446)
    count=0;worst=0.;peak=0.
    for i,j,faces in pairs[:50]:
        d=rng.uniform(-1,1,6)
        r=.008
        w=p.copy();w[[i,j]]+=d.reshape(2,3)*r
        def exact(tag,z,s):
            a,b=(i,j) if tag=='i' else (j,i)
            u,v=orientations(w)
            v=v if z else u
            n=s*v[a]
            return (w[b,:2]-w[a,:2]+shapes(w)[b])@n-.5
        for tag,z,s,g,F in faces:
            H=exact(tag,z,s)
            e=np.max(abs(H-g-r*F@d))
            J=norm_bound(p,i,j,r)
            assert e<J,(i,j,e,J)
            U=guard_upper(p,i,j,(tag,z,s,g,F),r)
            assert all(H-g-r*F@d<=U),(i,j,H-g-r*F@d,U)
            count+=len(e.reshape(-1));worst=max(worst,float(e));peak=max(peak,float(e/J))
    return dict(exact_remainder_checks=count,max_remainder=worst,max_fraction_of_analytic_bound=peak)

def trial(n,p,L,r,base_width,out):
    cc=coeffs(p);sp=specification(p,L,r,cc)
    full=matrix(p,sp,r)
    x,H=primal_dual(full)
    if r==.008:
        _,H2=primal_dual(full,'highs-ipm')
    else:H2=None
    T=specification(p,L,r,cc,tight=True)
    TB=matrix(p,T,r,tight=True)
    _,J=primal_dual(TB,dump=out/f'dual{n}.npz' if r==.008 else None)
    if r==.008:
        _,J2=primal_dual(TB,'highs-ipm')
    else:J2=None
    data=dict(radius=r,pairs_guarded=len(sp[1]),hull=H,hull_cross_solver=H2,signed_upper_hull=J,signed_upper_cross_solver=J2,branches=[])
    if x is None:return data
    options=[('base',branch_ids(sp)),('hull_branch',branch_ids(sp,x,r))]
    for tag,q in options:
        B=matrix(p,sp,r,q)
        d,D=primal_dual(B)
        item=dict(name=tag,report=D,changed_branch_choices=sum(a!=b for a,b in zip(q,options[0][1])),finite=[])
        if d is not None:
            for t in FRACTIONS:
                Q=p+r*t*d[:3*n].reshape(-1,3)
                after,M=physical(Q)
                M.update(fraction=t,linear_predicted_width=L+r*t*D['primal'],
                         measured_improvement=base_width-M['width'])
                # Width change must be measured and all four routes compared,
                # not a rounded floating saving presented as exact.
                if (n<10 and r==.008 and t==1.) or M['measured_improvement']>2e-8:
                    pth=out/f'{n}_{str(r).replace(".","")}_{tag}_{str(t).replace(".","")}.csv'
                    M['verification']=saved(after,pth)
                item['finite'].append(M)
        data['branches'].append(item)
    return data

def run(base,out):
    assert sha(base)==BASE
    assert sha(Path('autoresearch/common/official_v20.ipynb'))==V20
    D=dict(groups(base));K={}
    for n,r in D.items():
        p,c=center(np.asarray(r,float));K[n]=min(c,float(grid_side(n)))
    for n in range(1,1001):K.setdefault(n,float(grid_side(n)))
    p,slo=model_control()
    init=[(5,p,'planted_active_angle'),(4,np.array([[x,y,0.] for x,y in itertools.product((-.5,.5),repeat=2)]),'jammed_area')]
    for n in CASES:init.append((n,np.asarray(D[n],float),'owned_non_grid'))
    H=dict(S13_SHA=BASE,v20=V20,cases=CASES,radii=RADII,score=False,records=[])
    for n,p,role in init:
        print(n,role,flush=True)
        p,L=center(p)
        w0=L if n<10 else float(verify((n,D[n]))[2])
        W=[]
        for r in RADII:
            Q=trial(n,p,L,r,w0,out)
            W.append(Q);h=Q['hull']
            print(n,r,h.get('primal'),h.get('guard_dual_lower'),[min([t['width'] for t in z['finite']],default=L) for z in Q['branches']],flush=True)
        control=saved(p,out/f'base_{n}.csv')
        safe,metadata=physical(p)
        shadow=saved(safe,out/f'shadow_{n}.csv')
        assert shadow['accepted']
        best=min([t['verification']['verified_width'] for d in W for z in d['branches'] for t in z['finite']
                  if 'verification' in t and t['verification']['accepted']],default=None)
        e=lift(K,n,best) if best is not None and best<w0 and n>=10 else {}
        R=dict(n=n,role=role,source_width=w0,source_routes=control,transport_safe_control=shadow,
               hypothetical_nominal_delta_01=sum(lift(K,n,w0-.01).values()) if n in CASES else None,
               slope_analytic=slo if n==5 else None,numeric_remainder_control=matrix_check(p,L),
               verified_best=best,best_verified_improvement=(w0-best if best is not None else None),
               actual_candidate_projection_no_commit=sum(e.values()),num_projected_targets=len(e),trials=W)
        H['records'].append(R)
        (out/'receipt.json').write_text(json.dumps(H,indent=2)+'\n')
    return H

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();p.out.mkdir(exist_ok=True,parents=True);run(p.baseline,p.out)
if __name__=='__main__':main()
