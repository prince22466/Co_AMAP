"""n190: three-arm supported hub, true 2-D guarded axis-aperture caps."""
import argparse,ctypes as C,hashlib,itertools,json,math
from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from ..ultra_ports.ports import Rings
from ..insert_configuration import ring
from ..ultra_318.strike import V20,fold,verts,intra,sat_pairs,flow,axis_lower,validate

COUNT=190
WIDTH=(13.99995,13.992)
EPS=3e-7
PAD=4e-7
TRIPLES=((0.0,118.,242.),(12.,117.,253.),(31.,160.,262.))
BETAS=((0.,0.,0.),(8.,-16.,11.),(-14.,19.,-9.))
PROFILES=((0,1,1,2,2,3,3,3,3),(0,0,1,1,2,2,2,3,3),(0,1,2,2,2,2,2,2,2))
HUBS=((0.,0.),(-.332,.217),(.274,-.283))
HUB_ANGLES=(0.,17.,34.)
SLIP=(0.,.24)
AUX_LIMIT=18

def fcp(a):
    return np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
def support_point(a,n):
    R=fcp(a);w=R@n
    # At exactly zero take the midpoint of the support face.
    return .5*np.sign(np.where(abs(w)<1e-12,0.,w))@R

def tip_connected(P,sites):
    loc={tuple(p):i for i,p in enumerate(sites)}
    if (0,0) not in loc:return np.empty((0,3)),()
    seen={(0,0)};q=deque(seen)
    while q:
        i,j=q.popleft()
        for u,v in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if (u,v) in loc and (u,v) not in seen:
                seen.add((u,v));q.append((u,v))
    take=[k for k,p in enumerate(sites) if tuple(p) in seen]
    return P[take],tuple(sorted(seen))

def one_core(L,v):
    ti,bi,wi,hi,ai,si=v
    center=np.array(HUBS[hi])+L/2
    theta0=np.deg2rad(HUB_ANGLES[ai])
    ang=np.deg2rad(TRIPLES[ti])
    d=np.c_[np.cos(ang),np.sin(ang)]
    seed=np.r_[center,theta0][None,:]
    active=[seed];branch=[]
    for j in range(3):
        vec=d[j];theta=ang[j]+np.deg2rad(BETAS[bi][j])
        root=center+support_point(theta0,vec)+support_point(theta,vec)+PAD*vec
        profile=PROFILES[(wi+j)%len(PROFILES)]
        ix=np.array([(a,b) for a,w in enumerate(profile) for b in range(-w,w+1)],int)
        x=ix*(1+PAD)
        x[:,1]+=SLIP[si]*np.sin(ix[:,0]*(.93+.18*j))
        P=np.c_[root+x@fcp(theta),np.full(len(ix),theta)]
        corners=verts(P)
        keep=np.all(corners>=PAD,axis=(1,2))&np.all(corners<=L-PAD,axis=(1,2))
        keep&=np.min((corners-center)@vec,axis=1)>=float(support_point(theta0,vec)@vec)+PAD*.22
        # The cone and optional direct collision guards leave no ambiguous
        # junction branch, even for an oblique leading support corner.
        for k in range(3):
            if k!=j:keep&=np.min((corners-center)@(vec-d[k]),axis=1)>=PAD*.22
        P=P[keep];sites=ix[keep]
        q,row=tip_connected(P,sites)
        if not len(q):return None
        branch.append(dict(n=len(q),max_station=max(u for u,w in row),
                           bearing_deg=float(np.rad2deg(theta)),root=root.tolist()))
        active.append(q)
    Q=np.r_[*active]
    sep=intra(Q)
    if sep<2e-8:return None
    return Q,dict(tag=list(v),core=len(Q),min_core_gap=sep,arms=branch,hub=center.tolist())

def standard13(L):
    h=.5*(1+L/14.)
    return (L-12*h)/2+h*np.arange(13)

def chord_credit(P,tau,L):
    a=np.minimum(np.pi/4,fold(P[:,2])+tau)
    v=np.cos(a)+np.sin(a)
    d=np.sum((v-1)/(v+1))
    return int(np.floor(13*L+d+2e-7)),float(d)

def eroded_polygons(P,shift,tau):
    # Minkowski polygons of the tilted square and centered axis unit.
    outlines=(verts(P)[:,:,None,:]+.5*np.array([[-1,-1],[-1,1],[1,-1],[1,1]])[None,None,:,:]).reshape(-1,16,2)
    result=[]
    for V in outlines:
        p=V[ConvexHull(V).vertices]
        U=np.roll(p,-1,axis=0)-p
        N=np.c_[U[:,1],-U[:,0]]/np.linalg.norm(U,axis=1)[:,None]
        b=np.sum(N*p,axis=1)-shift*np.sum(abs(N),axis=1)-tau/np.sqrt(2)-EPS
        i,j=np.triu_indices(len(p),1)
        d=N[i,0]*N[j,1]-N[i,1]*N[j,0]
        real=abs(d)>1e-10
        i,j,d=i[real],j[real],d[real]
        q=np.c_[(b[i]*N[j,1]-b[j]*N[i,1])/d,(b[j]*N[i,0]-b[i]*N[j,0])/d]
        q=q[np.max(q@N.T-b,axis=1)<=2e-10]
        if len(q)<3:continue
        result.append(q[ConvexHull(q).vertices])
    return result

class Aperture(Rings):
    def __init__(self):
        super().__init__()
        p=C.c_void_p;i=C.c_int;d=C.c_double;D=C.POINTER(d)
        self.intersect=self.bind('GEOSIntersection_r',p,p,p,p)
        self.extent=self.bind('GEOSGeom_getExtent_r',i,p,p,D,D,D,D)
        self.area_f=self.bind('GEOSArea_r',i,p,p,D)
    def poly(self,rect):
        return self.decode('POLYGON('+ring(rect)+')')
    def coords(self,r):
        z=[C.c_double() for _ in range(4)]
        assert self.extent(self.h,r,*[C.byref(w) for w in z])==1
        return [v.value for v in z]
    def area(self,r):
        z=C.c_double();assert self.area_f(self.h,r,C.byref(z))==1
        return z.value
    def polygons(self,r):
        t=self.typ(self.h,r)
        if t==3:
            if self.area(r)>0:yield r
        elif t in (6,7):
            for i in range(self.ngeom(self.h,r)):yield from self.polygons(self.geom(self.h,r,i))
    def overlay(self,P,L,shift,tau,X,Y,get_sites=False):
        h=self.h
        box=rectangle(.5-EPS,.5-EPS,L-.5+EPS,L-.5+EPS)
        U=self.poly(box)
        ob=eroded_polygons(P,shift,tau)
        encoded=self.decode('MULTIPOLYGON('+','.join('('+ring(x)+')' for x in ob)+')')
        B=self.union(h,encoded)
        A=self.difference(h,U,B)
        if not A:raise RuntimeError('invalid aperture difference')
        all_=list(self.polygons(A));area=sum(self.area(a) for a in all_)
        options=[];sites=[];edges=np.zeros((len(X),len(Y)),bool)
        try:
            for i,j in itertools.product(range(len(X)),range(len(Y))):
                x,y=X[i],Y[j];r=.5+EPS
                Q=self.poly(rectangle(x-r,y-r,x+r,y+r))
                try:
                    T=self.intersect(h,A,Q)
                    if not T:raise RuntimeError('invalid marker intersection')
                    try:
                        for z in self.polygons(T):
                            x0,y0,x1,y1=self.coords(z)
                            options.append([i,j,x0,y0,x1,y1])
                            edges[i,j]=True
                            if get_sites:
                                p=self.point(h,z)
                                if p:
                                    a=C.c_double();b=C.c_double()
                                    assert self.x(h,p,C.byref(a))==1 and self.y(h,p,C.byref(b))==1
                                    sites.append((a.value,b.value))
                                    self.free(h,p)
                                for rr in self.rings(z):
                                    for w in rr[:-1]:
                                        sites.append(tuple(w))
                    finally:self.free(h,T)
                finally:self.free(h,Q)
        finally:
            for ptr in (A,B,encoded,U):self.free(h,ptr)
        return edges,np.asarray(options).reshape(-1,6),len(all_),area,np.asarray(sites).reshape(-1,2)

def rectangle(x0,y0,x1,y1):return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])

def whole_core_cap(P,X,Y,L,edges,shift,tau):
    # Every perturbed core square contains this smaller nominal square.
    r=math.sqrt(2)*shift+tau/math.sqrt(2)+EPS
    s0=1-2*r
    if s0<=0:return int(edges.sum()),None
    theta=fold(P[:,2]);s=np.sin(theta);c=np.cos(theta)
    def occupy(xx,ax):
        d=abs(np.asarray(xx)[:,None]-P[:,ax])/s0
        h=(c+s)*.5
        raw=np.divide(h[None,:]-d,(c*s)[None,:],out=np.zeros_like(d),where=(s>1e-12)[None,:])
        val=np.where(s[None,:]>1e-12,np.minimum(np.maximum(0.,raw),(1./c)[None,:]),(d<.5-2*EPS).astype(float))
        return s0*val.sum(axis=1)
    ux=np.floor(L-occupy(X,0)+3*EPS).astype(int); uy=np.floor(L-occupy(Y,1)+3*EPS).astype(int)
    # A negative integer residual is inconsistent with any legal axis
    # count; it would also contradict validity of the nominal packed core.
    assert min(ux)>=0 and min(uy)>=0
    nx,ny=len(X),len(Y)
    A=np.zeros((nx+ny+2,nx+ny+2),dtype=np.int32)
    A[0,1:nx+1]=ux;A[1:nx+1,nx+1:nx+ny+1]=edges;A[nx+1:nx+ny+1,-1]=uy
    return int(maximum_flow(csr_array(A),0,len(A)-1).flow_value),(ux.tolist(),uy.tolist())

def clique_cover(opts,seed=211):
    if not len(opts):return [],0
    M=opts[:,:2]
    A=opts[:,2:4];B=opts[:,4:6]
    same=np.all(M[:,None,:]==M[None,:,:],axis=2)
    # If even the largest x and y separations are below one, the pair
    # cannot contain two distinct nonoverlapping axis tiles.
    bound=np.maximum(B[:,None,:]-A[None,:,:],B[None,:,:]-A[:,None,:])
    edges=same|np.all(bound<1.-2*EPS,axis=2)
    np.fill_diagonal(edges,False)
    best=[]
    rng=np.random.default_rng(seed)
    for k in range(7):
        alive=np.ones(len(opts),bool);partition=[]
        while np.any(alive):
            v=np.flatnonzero(alive)
            score=np.sum(edges[v][:,v],axis=1)+(0. if k==0 else .6*rng.random(len(v)))
            i=int(v[score.argmax()])
            clique=[i];alive[i]=False
            q=np.flatnonzero(alive&edges[i])
            while len(q):
                v=int(q[np.argmax(edges[q][:,q].sum(axis=1)+(0. if k==0 else .4*rng.random(len(q))))])
                alive[v]=False;clique.append(v)
                q=q[edges[v,q]]
            assert np.all(edges[np.ix_(clique,clique)]|np.eye(len(clique),dtype=bool))
            partition.append(clique)
        if not best or len(partition)<len(best):best=partition
    return best,int(np.sum(edges)//2)

def reconstruct(P,sites,L):
    # Finite lower only. Access to an aperture never counts as a tile.
    if len(sites):
        s=np.unique(sites.round(10),axis=0)
        s=s[np.all(s>.5+PAD,axis=1)&np.all(s<L-.5-PAD,axis=1)]
        q=np.c_[s,np.zeros(len(s))]
        near=cKDTree(q[:,:2]).query_ball_tree(cKDTree(P[:,:2]),1.415)
        i=np.repeat(np.arange(len(q)),list(map(len,near)));j=np.concatenate(near).astype(int) if len(near) else np.empty(0,int)
        use=np.ones(len(q),bool)
        if len(i):use[i[sat_pairs(q,P,i,j)<3e-8]]=False
        q=q[use]
        if len(q):
            a,b=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
            m=np.max(abs(q[a,:2]-q[b,:2]),axis=1)<1+4e-8
            ed=[set() for _ in q]
            for u,v in zip(a[m],b[m]):ed[u].add(v);ed[v].add(u)
            rng=np.random.default_rng(349);best=[]
            for k in range(24):
                avail=set(range(len(q)));pieces=[]
                wt=rng.random(len(q))
                while avail:
                    s=min(avail,key=lambda t:len(ed[t]&avail)+wt[t]*(.01 if k==0 else 3.))
                    pieces.append(s);avail.discard(s);avail.difference_update(ed[s])
                if len(pieces)>len(best):best=pieces
            Q=np.r_[P,q[best]]
        else:Q=P
    else:Q=P
    return Q

def lower_grid(P,L):
    k=np.arange(13)*(1+PAD)
    best=np.empty((0,3));free=L-1-k[-1]
    for a,b in itertools.product((.08,.5,.92),repeat=2):
        pts=np.array(list(itertools.product(.5+k+a*free,.5+k+b*free)))
        q=np.c_[pts,np.zeros(len(pts))]
        near=cKDTree(q[:,:2]).query_ball_tree(cKDTree(P[:,:2]),1.415)
        i=np.repeat(np.arange(len(q)),list(map(len,near)));j=np.concatenate(near).astype(int)
        use=np.ones(len(q),bool)
        use[i[sat_pairs(q,P,i,j)<3e-8]]=False
        if sum(use)>len(best):best=q[use]
    return np.r_[P,best]

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    ov=Aperture();report=[]
    try:
        for L in WIDTH:
            X=standard13(L);all_=[];rows=[]
            for tag in itertools.product(range(3),range(3),range(3),range(3),range(3),range(2)):
                c=one_core(L,tag)
                if c is None:continue
                P,r=c
                cap,U=chord_credit(P,0.,L)
                r.update(credit=U,slice_cap=cap,standard_flow=len(P)+flow(P,X,X,L)['bound'])
                r['preflight']=min(r['standard_flow'],cap)
                rows.append(r);all_.append(P)
            order=sorted(range(len(rows)),key=lambda i:(-rows[i]['preflight'],-rows[i]['credit'],-rows[i]['core']))
            # Budget: coherent material geometry is screened in closed form;
            # only the most favorable margins enter the 2-D aperture solve.
            chosen=order[:AUX_LIMIT]
            material=[]
            for j in chosen:
                P=all_[j];r=rows[j];record=[]
                for shift,tau in ((0.,0.),(.015,math.radians(1.0))):
                    z,A,comp,area,sites=ov.overlay(P,L,shift,tau,X,X,get_sites=(shift==0.))
                    b,C=whole_core_cap(P,X,X,L,z,shift,tau)
                    groups,ep=clique_cover(A)
                    rr,shadow=chord_credit(P,tau,L)
                    rec=dict(shift=shift,rotation=tau,total_cap=len(P)+min(b,len(groups),rr-len(P)),
                        flow_cap=len(P)+b,clique_cap=len(P)+len(groups),apertures=int(z.sum()),
                        flow_line_caps=C,options=len(A),option_conflicts=ep,free_center_area=area,
                        free_center_components=comp,clique_cover=groups,option_extents=A.tolist())
                    record.append(rec)
                    if shift==0.:
                        Q=reconstruct(P,sites,L);W=lower_grid(P,L)
                        if len(W)>len(Q):Q=W
                        material.append((len(Q),j,Q))
                r['aperture_checks']=record
            m=max(material,key=lambda r:(r[0],-np.max(np.ptp(verts(r[2]).reshape(-1,2),axis=0))))
            W=validate(out,m[-1],len(m[-1]),L)
            R=dict(L=L,tested=len(rows),analytic_tag_budget=486,max_standard=max(r['preflight'] for r in rows),
                   possible=sum(r['preflight']>=COUNT for r in rows),aperture_models=len(chosen),
                   max_exact_aperture=max(rows[j]['aperture_checks'][0]['total_cap'] for j in chosen),
                   max_robust_aperture=max(rows[j]['aperture_checks'][1]['total_cap'] for j in chosen),
                   actual=W,actual_tag=rows[m[1]]['tag'],rows=rows)
            report.append(R)
            print('box',L,'tested',R['tested'],'simple cap',R['max_standard'],'2D cap',R['max_exact_aperture'],
                  'mobile cap',R['max_robust_aperture'],'actual',W['n'],W['side'],flush=True)
            (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:ov.close()
if __name__=='__main__':main()
