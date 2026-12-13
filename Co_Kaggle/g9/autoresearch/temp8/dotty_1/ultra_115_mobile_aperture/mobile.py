"""Mobile donor, all entrant bearings; guarded Minkowski compatibility screens."""
import argparse,ctypes as C,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,HalfspaceIntersection
from ..ultra_190_y.aperture import Aperture,rectangle,ring
from ..ultra_318.strike import V20,verts,hv,intra,sat_pairs,validate
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify

EPS=1e-6
WIDTHS=(10.99995,10.992)
DONOR=(109,110)
GUARDS=((0.,0.),(.032,2.),(.06,3.),(.09,4.),(.12,6.),(.15,8.),
        (.175,9.),(.20,10.),(.23,12.),(.26,13.),(.29,15.))
BASE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'

def support(x):return np.abs(np.cos(x))+np.abs(np.sin(x))

def secure_core(P,s,tau):
    # Max of support(theta+angle error) uses either bin endpoints or the
    # quadrant diagonal(s); r is the world x/y L-infinity shift guard.
    a=P[:,2];aa=np.maximum(support(a-tau),support(a+tau))
    aa=np.where(np.ceil((a-tau-np.pi/4)/(np.pi/2))<=
                np.floor((a+tau-np.pi/4)/(np.pi/2)),np.sqrt(2.),aa)
    return (0.5-s*aa)/support(tau)-EPS

def donor_domains(P,L,r,tau):
    """Necessary interval closure for every donor, with no branches committed."""
    # Lower actual wall support within an angular range.
    a=P[:,2]
    near_axis=np.ceil((a-tau)/(np.pi/2))<=np.floor((a+tau)/(np.pi/2))
    w=np.where(near_axis,.5,.5*np.minimum(support(a-tau),support(a+tau)))-EPS
    h0=(.5/support(tau)-EPS)
    low=np.maximum(P[:,:2]-r,w[:,None]);high=np.minimum(P[:,:2]+r,L-w[:,None])
    vlow=low.copy();vhigh=high.copy()
    ii,jj=np.triu_indices(len(P),1)
    E=P[ii,:2]-P[jj,:2]
    close=np.linalg.norm(np.maximum(0.,np.abs(E)-2*r),axis=1)<4*h0+8*EPS
    ii,jj=ii[close],jj[close]
    a1,a2=a[ii],a[jj]
    A=np.stack((a1,a1+np.pi/2,a2,a2+np.pi/2,
                a1+np.pi,a1+3*np.pi/2,a2+np.pi,a2+3*np.pi/2),axis=1)
    N=np.stack((np.cos(A),np.sin(A)),axis=2)
    U=np.concatenate((N,-N),axis=2)
    bound=h0*(support(A-a1[:,None])+support(A-a2[:,None]))-4*EPS
    nearzero=np.abs(U)<1e-10
    nonzero=np.where(nearzero,1.,U)
    sweeps=0
    for _ in range(75):
        vmin=np.concatenate((low[ii],low[jj]),axis=1)
        vmax=np.concatenate((high[ii],high[jj]),axis=1)
        term=np.maximum(U*vmin[:,None,:],U*vmax[:,None,:])
        top=term.sum(axis=2)
        possible=top>=bound
        if not np.all(np.any(possible,axis=1)):
            return None,dict(sweeps=sweeps,unsat_donor_pairs=int(np.sum(~np.any(possible,axis=1))))
        remains=bound[:,:,None]+term-top[:,:,None]
        lengths=remains/nonzero
        lo=np.where(possible[:,:,None],np.where(U>1e-10,lengths-EPS,-np.inf),np.inf).min(axis=1)
        hi=np.where(possible[:,:,None],np.where(U< -1e-10,lengths+EPS,np.inf),-np.inf).max(axis=1)
        L0=low.copy();H0=high.copy()
        np.maximum.at(low,ii,lo[:,:2]);np.maximum.at(low,jj,lo[:,2:])
        np.minimum.at(high,ii,hi[:,:2]);np.minimum.at(high,jj,hi[:,2:])
        sweeps+=1
        if np.any(high<low):return None,dict(sweeps=sweeps,unsat_donor_box=True)
        if max(float(np.max(low-L0)),float(np.max(H0-high)))<EPS:break
    tightened=int(np.sum((low>vlow+EPS)|(high<vhigh-EPS)))
    return (low,high),dict(sweeps=sweeps,tightened_dimensions=tightened,
                           max_contraction=float(np.max((vhigh-vlow)-(high-low))))

def domain_footprints(P,low,high,tau):
    """Contained in every actually perturbed donor tile under asymmetrical intervals."""
    M=(low+high)*.5
    R=(high-low)*.5
    a=P[:,2]
    # Choose the better of the circular and nominal-axis-plus-turn bounds.
    aa=np.abs(np.cos(a));bb=np.abs(np.sin(a))
    nr=np.linalg.norm(R,axis=1)
    ma=np.maximum(aa*R[:,0]+bb*R[:,1],bb*R[:,0]+aa*R[:,1])
    ma=np.minimum(nr,ma+2*np.sin(tau/2)*nr)
    h=(.5-ma)/support(tau)-EPS
    return np.c_[M,a],h

def common_polygon(a,tau,R,steps=4):
    # For normals u0,u1 separated by g, any intervening unit normal has
    # positive coefficients in that basis with sum <= sec(g/2). Because
    # the translation-box support is subadditive/homogeneous, imposing
    # u_j*x+h_R(u_j) <= .5*cos(g/2)-EPS guarantees ALL in-between normals.
    shift=np.linspace(-tau,tau,steps+1) if tau>1e-14 else np.array([0.])
    q=a+np.pi/2*np.arange(4)[:,None]+shift[None,:]
    U=np.c_[np.cos(q.ravel()),np.sin(q.ravel())]
    B=.5*np.cos(tau/steps)-np.abs(U)@R-EPS
    assert min(B)>0.
    H=HalfspaceIntersection(np.c_[U,-B],np.zeros(2)).intersections
    return H[ConvexHull(H).vertices]

def geometry(P,L,s,tau,ov,nb,drop=(),footprints=None,poly_domains=None):
    pick=np.array([i for i in range(len(P)) if i not in drop],int)
    Q,r=(P[pick],secure_core(P[pick],s,tau)) if footprints is None else footprints
    assert min(r)>0.
    local=verts(Q);D=Q[:,:2,None].transpose(0,2,1)
    B=D+(local-D)*(2*r[:,None,None])
    if poly_domains is not None:
        low,high=poly_domains
        mid=(low+high)*.5
        R=(high-low)*.5
        B=[center+common_polygon(a,tau,rr) for center,a,rr in zip(mid,P[:,2],R)]
    blocks=[];sites=[];stats=[]
    ker=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
    for i in range(nb):
        a,b=np.pi/2*np.array([i,i+1])/nb;z=.5*(a+b)
        v=.5*min(float(support(a)),float(support(b)))-EPS
        u=.5/support(.5*(b-a))-EPS
        zz=ker@np.array([[np.cos(z),np.sin(z)],[-np.sin(z),np.cos(z)]])*(2*u)
        if poly_domains is None:
            O=(B[:,:,None,:]+zz[None,None,:,:]).reshape(-1,16,2)
        else:
            zz=common_polygon(z,.5*(b-a),np.zeros(2),steps=2)
            O=[(B0[:,None,:]+zz[None,:,:]).reshape(-1,2) for B0 in B]
        obs=[q[ConvexHull(q).vertices] for q in O]
        U=ov.poly(rectangle(v,v,L-v,L-v))
        encoded=ov.decode('MULTIPOLYGON('+','.join('('+ring(y)+')' for y in obs)+')')
        G=ov.union(ov.h,encoded)
        A=ov.difference(ov.h,U,G)
        if not A:raise RuntimeError('invalid overlay difference')
        pieces=[]
        try:
            for poly in ov.polygons(A):
                box=ov.coords(poly); x0,y0,x1,y1=box
                nx=max(1,int(np.ceil((x1-x0)/.32)));ny=max(1,int(np.ceil((y1-y0)/.32)))
                if nx==ny==1:
                    blocks.append([i,x0-EPS,y0-EPS,x1+EPS,y1+EPS]);pieces.append(box)
                else:
                    X=np.linspace(x0,x1,nx+1);Y=np.linspace(y0,y1,ny+1)
                    for j,k in itertools.product(range(nx),range(ny)):
                        c=ov.poly(rectangle(X[j]-EPS,Y[k]-EPS,X[j+1]+EPS,Y[k+1]+EPS))
                        sub=ov.intersect(ov.h,poly,c)
                        try:
                            for q in ov.polygons(sub):
                                p0,q0,p1,q1=ov.coords(q)
                                blocks.append([i,p0-EPS,q0-EPS,p1+EPS,q1+EPS]);pieces.append([p0,q0,p1,q1])
                        finally:ov.free(ov.h,sub);ov.free(ov.h,c)
                ptr=ov.point(ov.h,poly)
                try:
                    X=C.c_double();Y=C.c_double()
                    assert ov.x(ov.h,ptr,C.byref(X))==1 and ov.y(ov.h,ptr,C.byref(Y))==1
                    sites.append([X.value,Y.value,z])
                finally:ov.free(ov.h,ptr)
            stats.append([len(pieces),ov.area(A)])
        finally:
            for ptr in (A,G,encoded,U):ov.free(ov.h,ptr)
    return np.asarray(blocks).reshape(-1,5),np.asarray(sites).reshape(-1,3),stats

def clique(box,nb):
    n=len(box)
    if n==0:return [],0
    # Every square contains a disk radius 1/2. Further, use SAT on the
    # two fixed interior squares common to the respective angle bins.
    w=(box[:,1:3]+box[:,3:5])*.5; r=box[:,3:5]-w
    t=np.pi/2*(box[:,0]+.5)/nb
    H=.5/support(np.pi/4/nb)-EPS
    D=w[:,None,:]-w[None,:,:];R=r[:,None,:]+r[None,:,:]
    edge=np.sum((np.abs(D)+R)**2,axis=2)<(1.-6*EPS)**2
    overlap=np.ones((n,n),dtype=bool)
    for k in range(4):
        a=t[:,None] if k<=1 else t[None,:]
        a=a+(k%2)*np.pi/2
        u=np.stack((np.cos(a),np.sin(a)),axis=2)
        z=np.abs(np.sum(D*u,axis=2))+np.sum(R*np.abs(u),axis=2)
        overlap&=z<H*(support(a-t[:,None])+support(a-t[None,:]))-6*EPS
    edge|=overlap
    np.fill_diagonal(edge,False)
    best=[]
    rng=np.random.default_rng(411)
    for trial in range(5):
        live=np.ones(n,dtype=bool); rows=[]
        while np.any(live):
            v=np.flatnonzero(live)
            scores=edge[v][:,v].sum(axis=1)+(0 if trial==0 else .7*rng.random(len(v)))
            i=int(v[scores.argmax()]); candidates=v[edge[i,v]]
            group=[i];live[i]=False
            while len(candidates):
                j=int(candidates[(edge[candidates][:,candidates].sum(axis=1)+
                                   (0 if trial==0 else .5*rng.random(len(candidates)))).argmax()])
                group.append(j);live[j]=False
                candidates=candidates[edge[j,candidates]]
            assert np.all(edge[np.ix_(group,group)]|np.eye(len(group),dtype=bool))
            rows.append(group)
        if not best or len(rows)<len(best):best=rows
    return best,int(np.sum(edge)//2)

def run_case(ov,P,L,r,deg,nb,drop=(),propagate=False,polygon=False):
    tau=np.deg2rad(deg)
    extra={};fc=None;D=None
    if propagate:
        D,extra=donor_domains(P,L,r,tau)
        if D is None:
            return dict(raw_cap=0,additions_cap=0,move=r,rotation=deg,bins=nb,drop=list(drop),
                        cells=0,options=[],cover=[],donor_domains=extra),np.empty((0,3))
        fc=domain_footprints(P,*D,tau)
        # Intersect against both valid footprint sets if useful; using just
        # the wall/neighbor tightened domains here keeps replay compact.
    B,S,Q=geometry(P,L,r,tau,ov,nb,drop,fc,D if polygon else None)
    cover,edges=clique(B,nb)
    return dict(raw_cap=len(P)-len(drop)+len(cover),additions_cap=len(cover),
                move=r,rotation=deg,bins=nb,drop=list(drop),cells=len(B),
                incompatible_pairs=edges,max_bin_area=max(x[1] for x in Q),
                cover=cover,options=B.tolist(),bin_area=[q[1] for q in Q],donor_domains=extra,polygon=polygon),S

def centered(P,L):
    V=verts(P).reshape(-1,2);Q=P.copy()
    Q[:,:2]+=.5*(L-V.max(axis=0)-V.min(axis=0))
    return Q

def donors(path):
    return {n:np.asarray(p,float) for n,p in groups(path) if n in DONOR}

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--polygon-only',action='store_true');args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    b=Path('submission_13.csv')
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    Q=donors(b);all_rows=[]
    ov=Aperture()
    try:
        # Positive aperture control: four unit corner squares in L=1+sqrt(2)
        # and a center entrant at 45 degrees. Deliberate 4e-7 physical spacing.
        L=2+np.sqrt(.5)+1.6e-6
        P=np.array([[x,y,0.] for x,y in itertools.product((.5+4e-7,L-.5-4e-7),repeat=2)])
        A,S=run_case(ov,P,L,0.,0.,32)
        assert A['additions_cap']>=1
        H=np.r_[P,[[L/2,L/2,np.pi/4]]]
        v=validate(out,H,5,L)
        result=dict(benchmark=[BASE,V20],control=dict(cap=A['raw_cap'],witness=v),records=all_rows)
        A,S=run_case(ov,P,L,2e-6,.001,48,propagate=True)
        assert A['additions_cap']>=1
        result['control']['mobile_cap']=A['raw_cap']
        for L,n in (() if args.polygon_only else itertools.product(WIDTHS,DONOR)):
            for r,dt in GUARDS:
                A,S=run_case(ov,centered(Q[n],L),L,r,dt,24)
                A.update(donor=n,width=L)
                all_rows.append(A)
                print(f"{L:.5f} n{n} r={r:.3f} dt={dt:.1f} -> cap {A['raw_cap']} options {A['cells']}",flush=True)
                (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
                if A['raw_cap']>=119:break
        for L,n in (() if args.polygon_only else itertools.product(WIDTHS,DONOR)):
            for r,dt in ((.175,9.),(.20,10.),(.21,10.),(.22,10.),(.23,12.),(.26,13.)):
                A,S=run_case(ov,centered(Q[n],L),L,r,dt,48,propagate=True)
                A.update(donor=n,width=L)
                all_rows.append(A)
                print(f"joint {L:.5f} n{n} r={r:.3f} dt={dt:.1f} -> cap {A['raw_cap']} options {A['cells']}, domains {A['donor_domains']}",flush=True)
                (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
                if A['raw_cap']>=120:break
        A,S=run_case(ov,P,L if args.polygon_only else 2+np.sqrt(.5)+1.6e-6,
                     2e-6,.001,48,propagate=True,polygon=True)
        assert A['additions_cap']>=1
        result['control']['polygon_cap']=A['raw_cap']
        for L,n in itertools.product(WIDTHS,DONOR):
            for r,dt in ((.175,9.),(.20,10.),(.21,10.),(.22,10.),(.23,12.),(.26,13.)):
                A,S=run_case(ov,centered(Q[n],L),L,r,dt,48,propagate=True,polygon=True)
                A.update(donor=n,width=L)
                all_rows.append(A)
                print(f"polygon {L:.5f} n{n} r={r:.3f} dt={dt:.1f} -> cap {A['raw_cap']} options {A['cells']}",flush=True)
                (out/'report.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
                if A['raw_cap']>=120:break
    finally:
        ov.close()

if __name__=='__main__':main()
