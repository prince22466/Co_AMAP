"""Joint continuous translations of two unequal polyomino motifs against exact corner frames."""
import argparse, ctypes as C, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from ..insert_configuration import Overlay, rectangles, ring, fixed_vertices
from .. import interlock_overlay as I
from ..ultra_slip.islands import safety,rot
from autoresearch.common.geometry import bounds,side,groups,grid_side
S=Path(__file__).parent
EPS=7e-8
class Continuous(Overlay):
    def __init__(self):
        super().__init__()
        P=C.c_void_p;Q=C.c_int;U=C.c_uint;D=C.c_double
        self.cdt=self.bind('GEOSConstrainedDelaunayTriangulation_r',P,P,P)
        self.ngeo=self.bind('GEOSGetNumGeometries_r',Q,P,P)
        self.geom=self.bind('GEOSGetGeometryN_r',P,P,P,Q)
        self.exterior=self.bind('GEOSGetExteriorRing_r',P,P,P)
        self.coord=self.bind('GEOSGeom_getCoordSeq_r',P,P,P)
        self.x0=self.bind('GEOSCoordSeq_getX_r',Q,P,P,U,C.POINTER(D))
        self.y0=self.bind('GEOSCoordSeq_getY_r',Q,P,P,U,C.POINTER(D))
        self.area=self.bind('GEOSArea_r',Q,P,P,C.POINTER(D))
        self.type=self.bind('GEOSGeomTypeId_r',Q,P,P)
        self.ncoord=self.bind('GEOSCoordSeq_getSize_r',Q,P,P,C.POINTER(U))
    def size(self,q):
        s=C.c_double()
        assert self.area(self.h,q,C.byref(s))==1
        return s.value
    def polygon(self,p):
        return self.decode("POLYGON("+ring(p)+")")
    def blockers(self,rings):
        if not len(rings):return None
        G=self.decode("MULTIPOLYGON("+",".join("("+ring(x)+")" for x in rings)+")")
        q=self.union(self.h,G);self.free(self.h,G)
        if not q:raise RuntimeError('invalid overlay union')
        return q
    def decompose(self,Q):
        h=self.h
        if self.empty(h,Q):return np.empty((0,3,2))
        H=self.cdt(h,Q)
        if not H:raise RuntimeError('triangulation failed')
        a=[];area=self.size(Q)
        try:
            def visit(g):
                if self.type(h,g)==3:
                    k=self.coord(h,self.exterior(h,g))
                    len0=C.c_uint();assert self.ncoord(h,k,C.byref(len0))==1
                    assert len0.value==4,(len0.value,area)
                    x=C.c_double();y=C.c_double();out=[]
                    for t in range(3):
                        assert self.x0(h,k,t,C.byref(x))==1 and self.y0(h,k,t,C.byref(y))==1
                        out.append([x.value,y.value])
                    a.append(out)
                else:
                    for i in range(self.ngeo(h,g)):visit(self.geom(h,g,i))
            visit(H)
            P=np.asarray(a).reshape(-1,3,2)
            v=P[:,1:]-P[:,:1]
            det=v[:,0,0]*v[:,1,1]-v[:,0,1]*v[:,1,0]
            m=det<0;P[m]=P[m][:,[0,2,1]]
            assert abs(sum(abs(det))*.5-area)<=1e-8*(1+area),(len(P),area,sum(abs(det))*.5)
            return P[abs(det)>1e-16]
        finally:self.free(h,H)
    def free_domain(self,frame,motif,L,guard):
        h=self.h
        lim=fixed_vertices(motif)
        low=-guard-lim.min(axis=(0,1));hi=L+guard-lim.max(axis=(0,1))
        if min(hi-low)<=1e-12:return np.empty((0,3,2))
        framebox=self.polygon(rectangles(low,hi))
        old=I.PAD;I.PAD=-guard
        try:B=self.blockers(I.obstacles(frame,motif,low,hi))
        finally:I.PAD=old
        try:
            if B is None:return self.decompose(framebox)
            free=self.difference(h,framebox,B)
            if not free:raise RuntimeError('obstacle difference failed')
            try:return self.decompose(free)
            finally:self.free(h,free)
        finally:
            self.free(h,framebox)
            if B is not None:self.free(h,B)
    def point_xy(self,q):
        h=self.h;p=self.point(h,q)
        if not p:return None
        try:
            x=C.c_double();y=C.c_double()
            if self.x(h,p,C.byref(x))!=1 or self.y(h,p,C.byref(y))!=1:return None
            return np.array([x.value,y.value])
        finally:self.free(h,p)
def clipping(A,B):
    # Recover absolute A position in triangle A∩(B-d). Both inputs CCW.
    p=np.asarray(A).copy()
    for a,b in zip(B,np.roll(B,-1,axis=0)):
        v=b-a;Z=[]
        if not len(p):return None
        value=v[0]*(p[:,1]-a[1])-v[1]*(p[:,0]-a[0])
        for i,j in zip(range(len(p)),np.roll(np.arange(len(p)),-1)):
            c,d=value[i],value[j]
            if c>=-2e-10:Z.append(p[i])
            if (c<0<d or d<0<c) and abs(c-d)>1e-15:Z.append((d*p[i]-c*p[j])/(d-c))
        p=np.array(Z)
    return p.mean(axis=0) if len(p) else None
def couple(O,A,B,P,Q,guard):
    if not len(P) or not len(Q):return None,0
    low=Q.min(axis=(0,1))-P.max(axis=(0,1))
    hi=Q.max(axis=(0,1))-P.min(axis=(0,1))
    old=I.PAD;I.PAD=-guard
    try:bad=O.blockers(I.obstacles(A,B,low,hi))
    finally:I.PAD=old
    trials=0
    try:
        for i,j in itertools.product(range(len(P)),range(len(Q))):
            a,b=P[i],Q[j]
            z=(b[:,None,:]-a[None,:,:]).reshape(-1,2)
            hull=z[ConvexHull(z).vertices]
            trials+=1
            base=O.polygon(hull)
            try:
                if bad is None:d=O.point_xy(base)
                else:
                    free=O.difference(O.h,base,bad)
                    if not free:raise RuntimeError('joint difference failed')
                    try:
                        if O.empty(O.h,free):continue
                        d=O.point_xy(free)
                    finally:O.free(O.h,free)
                if d is None:continue
                q=clipping(a,b-d)
                if q is None:continue
                U=A.copy();V=B.copy();U[:,:2]+=q;V[:,:2]+=q+d
                return dict(poses=np.r_[U,V],translationA=q.tolist(),translationB=(q+d).tolist(),difference=d.tolist()),trials
            finally:O.free(O.h,base)
        return None,trials
    finally:
        if bad is not None:O.free(O.h,bad)
def axis_frame(L,w1,w2,extra=0):
    a=[(.5+i,.5+j,0.) for j,w in enumerate(w1) for i in range(w)]
    b=[(L-.5-i,L-.5-j,0.) for j,w in enumerate(w2) for i in range(w)]
    p=[(.5,L-.5,0.),(L-.5,.5,0.)]
    if extra==1:p.append((L-3.5,L-2.67,0.))
    if extra==2:p.append((L-3.5,L-2.79,0.))
    q=np.array(a+b)
    for x in p:
        if np.all(np.max(abs(q[:,:2]-np.array(x[:2])),axis=1)>=1-2e-12):
            q=np.r_[q,[x]]
    return q
def motif(n,pattern,angle):
    if pattern==0:seq=[2]*((n+1)//2)
    elif pattern==1:seq=[3,3,2,2,1,1,1,1]
    elif pattern==2:seq=[1,2,3,3,2,1,1,1]
    elif pattern==3:seq=[2,2,3,2,2,2,2]
    elif pattern==4:seq=[1,1,2,2,3,2,2,2]
    else:seq=[3,2,2,3,2,1,1,1]
    pts=[];left=n
    bias=(0.,-.17,-.37,.19,.08,0.,0.,0.)
    for j,k in enumerate(seq):
        k=min(k,left);left-=k
        off=bias[j] if pattern in (3,4,5) else 0.
        pts.extend([(i+off,j) for i in range(k)])
        if left==0:break
    assert len(pts)==n
    q=np.asarray(pts)
    q=q-(q.min(axis=0)+q.max(axis=0))/2
    return np.c_[q@rot(angle),np.full(n,angle)]
def control(O,f):
    L=3.000014
    br=np.array([(2,0),(2,1),(0,2),(2,2)],float)*(1+3e-6)+.500002
    F=np.c_[br,np.zeros(len(br))]
    A=np.asarray([[0,0,0],[1,0,0],[0,1,0]],float)
    B=np.asarray([[0,0,0],[0,1,0]],float)
    da=O.free_domain(F,A,L,-EPS);db=O.free_domain(F,B,L,-EPS)
    out,z=couple(O,A,B,da,db,-EPS)
    assert out is not None
    clipped=out['poses'];u=fixed_vertices(clipped[:3]);v=fixed_vertices(clipped[3:])
    aabb=np.prod(np.maximum(0,np.minimum(u.max(axis=(0,1)),v.max(axis=(0,1)))-np.maximum(u.min(axis=(0,1)),v.min(axis=(0,1)))))
    assert aabb>.85,aabb
    w=safety(np.r_[F,clipped],f/'interlocked9.csv',L)
    L=2+1/math.sqrt(2)+6e-6
    frame=np.array([[.500001,.500001,0.],[L-.500001,.500001,0.],[.500001,L-.500001,0.]])
    A=np.array([[0.,0.,0.]]);B=np.array([[0.,0.,np.pi/4]])
    q,j=couple(O,A,B,O.free_domain(frame,A,L,-EPS),O.free_domain(frame,B,L,-EPS),-EPS)
    assert q is not None
    W=safety(np.r_[frame,q['poses']],f/'mixed5.csv',L)
    # A packed 3x3 with two deliberately too-large motifs adds a tenth unit.
    A=np.asarray([[0,0,0],[1,0,0],[0,1,0]],float)
    V=np.asarray([[0,0,0],[0,1,0],[1,0,0]],float)
    N,k=couple(O,A,V,O.free_domain(F,A,3.000014,EPS),O.free_domain(F,V,3.000014,EPS),EPS)
    assert N is None
    return dict(interlock9=w,actual_bounding_box_overlap=aabb,triangles=[len(da),len(db)],interlock_trials=z,positive_mixed5=W,negative10=True)
def bank(n,mode=0):
    ratios=((1,4),(2,7),(5,16),(1,3),(3,8))
    # Opposite geometrical pieces can use either handedness and different
    # axis-angle magnitudes. Crossing rectangles are not needed.
    for p,(i,j),sign in itertools.product(range(6),ratios,(-1,1)):
        a=sign*2*math.atan2(i,j)
        if mode:a+=math.pi/2
        yield [n,p,i,j,sign,mode],motif(n,p,a)
def one(O,n,L,recipe,strict_limit=6,frame_override=None,modes=(0,)):
    F=axis_frame(L,*recipe) if frame_override is None else frame_override;c=len(F);miss=n-c
    lo=max(5,miss-11);hi=min(11,miss-5)
    results=dict(n=n,L=L,recipe=recipe,frame=c,prototypes=0,nonempty=0,
                 motif_pairs=0,triangles=0,relaxed_survivors=0,strict_attempts=0,witnesses=[])
    if lo>hi:return results
    Test={}
    for t in range(lo,hi+1):
        ss=[]
        for token,g in itertools.chain.from_iterable(bank(t,m) for m in modes):
            r=O.free_domain(F,g,L,EPS);results['prototypes']+=1
            if len(r):ss.append((token,g,r));results['nonempty']+=bool(len(r))
        Test[t]=ss
    for j in range(lo,hi+1):
        k=miss-j
        if k<j:continue
        for A,B in itertools.product(Test[j],Test[k]):
            if A[0]==B[0] or (j==k and A[0]>B[0]):continue
            if A[0][2:4]==B[0][2:4]:continue
            results['motif_pairs']+=1
            out,nn=couple(O,A[1],B[1],A[2],B[2],EPS)
            results['triangles']+=nn
            if out is None:continue
            results['relaxed_survivors']+=1
            if results['strict_attempts']>=strict_limit:continue
            results['strict_attempts']+=1
            q,s=couple(O,A[1],B[1],O.free_domain(F,A[1],L,-EPS),O.free_domain(F,B[1],L,-EPS),-EPS)
            if q is None:continue
            pts=np.r_[F,q.pop('poses')]
            results['witnesses'].append((A[0],B[0],q,pts))
            if len(results['witnesses'])>=2:return results
    return results
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(arg.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    F=[([4,2,1],[5,4,3,3,1],1),([4,3,1],[5,4,3,2,1],0),([3,2,1],[5,4,3,2,1],0),
       ([4,2,1],[5,4,4,2,1],0),([4,2,2],[5,5,3,2,1],0),
       ([4,2,1],[5,4,3,3,1],2),([5,2,1],[5,4,3,3,1],0)]
    W=Continuous()
    try:
        data=dict(control=control(W,o),records=[],offers=[])
        print('controls',data['control']['interlock9']['side'],data['control']['positive_mixed5']['side'],flush=True)
        for n,L,rules in ((42,6.9997,F),(41,6.9266,F),(40,6.9997,F[:3])):
            for i,rec in enumerate(rules):
                q=one(W,n,L,rec)
                Z=[]
                for j,(A,B,t,P) in enumerate(q['witnesses']):
                    v=safety(P,o/f'witness_{n}_{i}_{j}.csv',L)
                    Z.append(dict(motifA=A,motifB=B,placement=t,verify=v))
                    if v['side']<base[n]-1e-8:data['offers'].append(dict(n=n,verified=v,old=base[n]))
                q['witnesses']=Z
                data['records'].append(q)
                print(n,i,q['frame'],q['nonempty'],q['motif_pairs'],q['relaxed_survivors'],[x['verify']['side'] for x in Z],flush=True)
                (o/'receipt.json').write_text(json.dumps(data,indent=2,default=lambda u:u.item()))
    finally:
        W.close()
if __name__=='__main__':main()
