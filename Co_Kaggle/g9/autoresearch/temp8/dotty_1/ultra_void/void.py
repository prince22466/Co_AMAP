"""Void-first calibration: move equal exclusions before reconstructing rigid squares."""
import argparse,ctypes as C,hashlib,io,itertools,json,math
from ctypes.util import find_library
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from scipy.spatial import ConvexHull
from autoresearch.common.geometry import groups,save_candidates
from autoresearch.common.score_official import verify

V20_SHA='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
GUARD=3e-7
PHI=math.pi/2
SIGNS=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])

def dirs(t):
    return np.array([[math.cos(t),math.sin(t)],[-math.sin(t),math.cos(t)]])

def support(dims,theta,N):
    return abs(np.asarray(N)@dirs(theta).T)@(.5*np.asarray(dims))

def poly(s):
    x,y,a,w,h=s
    return (np.asarray([x,y])+(SIGNS*np.asarray([w,h]))@dirs(a)).round(13)

def box(low,high):
    x,y=low;z,w=high
    return np.array([[x,y],[z,y],[z,w],[x,w]])

def gap(a,b):
    # Exact SAT candidate normals for two oriented rectangles.
    a,b=np.asarray(a),np.asarray(b)
    U=np.r_[dirs(a[2]),dirs(b[2])]
    return float(np.max(abs(U@(a[:2]-b[:2]))-support(a[3:],a[2],U)-support(b[3:],b[2],U)))

def plaques(L,w,t):
    d=L/4;mid=L/2
    P=np.array([[mid,d/2,0.,w,d],[mid,1.5*d,0.,w,d],[mid,2.5*d,0.,w,d],[mid,3.5*d,0.,w,d]])
    # First slide two internal plaques sideways without any changes in heights.
    f=min(1.,t*3)
    P[1,0]=mid+(w/2-mid)*f
    P[2,0]=mid+(L-w/2-mid)*f
    # Then slide their wall attachments to the midway level.
    g=max(0.,min(1.,t*3-1))
    P[1:3,1]+=g*(mid-P[1:3,1])
    # Finally turn the end plaques while hugging their supports at the walls.
    a=max(0.,min(1.,t*3-2))*PHI
    hb=support((w,d),a,[0,1])
    P[0,:3]=mid,hb,a
    P[3,:3]=mid,L-hb,a
    assert min(min(gap(a,b),0.) for a,b in itertools.combinations(P,2))>=-1e-10
    for p in P:
        p0=poly(p)
        assert np.min(p0)>-1e-10 and np.max(p0)<L+1e-10
    return P

def ring(p):
    p=np.vstack((p,p[0]))
    return '('+','.join(f'{x:.17g} {y:.17g}' for x,y in p)+')'

class Geometry:
    def __init__(self):
        p=C.c_void_p;i=C.c_int
        self.lib=C.CDLL(find_library('geos_c'))
        self.h=self.bind('GEOS_init_r',p)()
        self.finish=self.bind('GEOS_finish_r',None,p)
        self.make=self.bind('GEOSWKTReader_create_r',p,p)
        self.read=self.bind('GEOSWKTReader_read_r',p,p,p,C.c_char_p)
        self.release_reader=self.bind('GEOSWKTReader_destroy_r',None,p,p)
        self.free=self.bind('GEOSGeom_destroy_r',None,p,p)
        self.union=self.bind('GEOSUnaryUnion_r',p,p,p)
        self.difference=self.bind('GEOSDifference_r',p,p,p,p)
        self.typ=self.bind('GEOSGeomTypeId_r',i,p,p)
        self.ngeom=self.bind('GEOSGetNumGeometries_r',i,p,p)
        self.geom=self.bind('GEOSGetGeometryN_r',p,p,p,i)
        self.area_f=self.bind('GEOSArea_r',i,p,p,C.POINTER(C.c_double))
        self.reader=self.make(self.h)
    def bind(self,name,restype,*argtypes):
        f=getattr(self.lib,name); f.restype=restype; f.argtypes=argtypes
        return f
    def close(self):
        self.release_reader(self.h,self.reader)
        self.finish(self.h)
    def decode(self,s):
        r=self.read(self.h,self.reader,s.encode('ascii'))
        if not r:raise RuntimeError(('invalid geometry',s))
        return r
    def components(self,g):
        t=self.typ(self.h,g)
        if t==3:
            d=C.c_double()
            if not self.area_f(self.h,g,C.byref(d)):raise RuntimeError('invalid polygon area')
            return [d.value] if d.value>2e-12 else []
        if t==6 or t==7:
            return [a for i in range(self.ngeom(self.h,g)) for a in self.components(self.geom(self.h,g,i))]
        return []
    def measure(self,bound,ob):
        D=self.decode('POLYGON('+ring(bound)+')')
        Z=self.decode('MULTIPOLYGON('+','.join('('+ring(P)+')' for P in ob)+')')
        W=self.union(self.h,Z);F=None
        try:
            if not W:raise RuntimeError('invalid overlay union')
            F=self.difference(self.h,D,W)
            if not F:raise RuntimeError('invalid overlay difference')
            a=self.components(W);b=self.components(F)
            return dict(obstacles=len(a),void_area=math.fsum(a),free_components=len(b),free_areas=sorted(b,reverse=True))
        finally:
            for g in (F,W,Z,D):
                if g:self.free(self.h,g)
    def topology(self,L,P):
        ob=[poly(s) for s in P];result=self.measure(box((0,0),(L,L)),ob)
        free={}
        for a,label in [(0.,'axis'),(PHI/2,'diagonal')]:
            r=support((1.,1.),a,[1,0])
            T=SIGNS@dirs(a)
            sol=[]
            for o in ob:
                v=(o[:,None,:]+T[None,:,:]).reshape(-1,2)
                sol.append(v[ConvexHull(v).vertices])
            free[label]=self.measure(box((r,r),(L-r,L-r)),sol)
        result['center_space']=free
        return result

def signed_normals(a,b):
    U=np.r_[dirs(a),dirs(b)]
    U=np.r_[U,-U]
    _,first=np.unique(U.round(10),axis=0,return_index=True)
    return U[sorted(first)]

class Model:
    def __init__(self,L,P,A):
        self.L=L
        self.A=np.asarray(A);self.N=len(A)
        self.P=np.asarray(P)
        self.lower=[];self.upper=[];self.integer=[]
        for a in A:
            r=support((1.,1.),a,[1,0])
            self.lower.extend([r+GUARD]*2);self.upper.extend([L-r-GUARD]*2);self.integer.extend([0,0])
        self.rows=[];self.lb=[];self.ub=[]
        self.binaries=0;self.groups=0;self.forbidden=0
        self.build()
    def row(self,ids,val,l=-np.inf,u=np.inf):
        self.rows.append((ids,val));self.lb.append(l);self.ub.append(u)
    def binary(self):
        z=len(self.lower)
        self.lower.append(0);self.upper.append(1);self.integer.append(1);self.binaries+=1
        return z
    def disjunction(self,ids,coeff,rhs):
        lo=np.asarray(self.lower)[ids];hi=np.asarray(self.upper)[ids]
        co=np.asarray(coeff);rhs=np.asarray(rhs)
        lower=np.sum(np.where(co>=0,co*lo,co*hi),axis=1)
        upper=np.sum(np.where(co>=0,co*hi,co*lo),axis=1)
        if np.any(lower>=rhs):return
        use=upper>=rhs
        co,lb,lower=co[use],rhs[use],lower[use]
        if len(lb)==0:
            self.forbidden+=1
            return
        if len(lb)==1:
            self.row(ids,list(co[0]),l=lb[0]);return
        z=[]
        for a,b,p in zip(co,lb,lower):
            id_=self.binary();z.append(id_)
            M=b-p+1e-9
            self.row([*ids,id_],[*a,-M],l=b-M)
        # One satisfied signed separating projection is necessary and sufficient.
        self.row(z,[1.]*len(z),l=1.,u=1.)
        self.groups+=1
    def build(self):
        for i,a in enumerate(self.A):
            ids=[2*i,2*i+1]
            for x,y,b,w,h in self.P:
                U=signed_normals(a,b)
                h=support((1.,1.),a,U)+support((w,h),b,U)
                self.disjunction(ids,U,h+U@np.asarray([x,y])+GUARD)
        for i,j in itertools.combinations(range(self.N),2):
            a,b=self.A[[i,j]]
            U=signed_normals(a,b)
            h=support((1.,1.),a,U)+support((1.,1.),b,U)
            self.disjunction([2*i,2*i+1,2*j,2*j+1],np.c_[-U,U],h+GUARD)
        # Identical orientations are exchangeable; choose a monotone x label.
        for a in np.unique(self.A):
            ids=np.flatnonzero(self.A==a)
            for i,j in zip(ids[:-1],ids[1:]):self.row([2*i,2*j],[1.,-1.],u=0.)
    def solve(self,seconds):
        if self.forbidden:return None,dict(status='disjunction empty',binaries=self.binaries)
        R=[];K=[];V=[]
        for i,(ids,v) in enumerate(self.rows):
            R.extend([i]*len(ids));K.extend(ids);V.extend(v)
        x=milp(np.zeros(len(self.lower)),integrality=self.integer,bounds=Bounds(self.lower,self.upper),
            constraints=LinearConstraint(coo_array((V,(R,K)),shape=(len(self.rows),len(self.lower))).tocsc(),self.lb,self.ub),
            options=dict(time_limit=seconds,mip_rel_gap=0.))
        return (None if x.x is None else np.c_[x.x[:2*self.N].reshape(-1,2),self.A]),dict(
            status=int(x.status),message=x.message,binaries=self.binaries,groups=self.groups,
            rows=len(self.rows),nodes=getattr(x,'mip_node_count',None))

def route_geometry(L,P,rows):
    Q=np.asarray(rows,float)
    R=np.c_[Q,np.ones((len(Q),2))]
    gap1=min(gap(a,b) for a,b in itertools.combinations(R,2))
    gap2=min(gap(a,b) for a,b in itertools.product(R,P))
    pixels=np.vstack([s[:2]+(SIGNS*s[3:])@dirs(s[2]) for s in R])
    lo=pixels.min(axis=0);hi=pixels.max(axis=0)
    if np.any(lo<0) or np.any(hi>L):raise AssertionError(('physical wall violation',lo,hi,L))
    if gap1<1.6e-7 or gap2<1.6e-7:raise AssertionError((gap1,gap2,L))
    return dict(wall_min_xy=lo.tolist(),wall_max_xy=hi.tolist(),
        wall_clearance=float(min(np.min(lo),np.min(L-hi))),tile_clearance=gap1,void_clearance=gap2)

def audit_csv(P,L,path):
    [(n,direct)]=list(groups(path))
    port={'direct_decimal':direct,'python_float':[[repr(float(v)) for v in x] for x in direct]}
    for label,mode in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        t=pd.read_csv(path,float_precision=mode).to_csv(index=False)
        df=pd.read_csv(io.StringIO(t),dtype=str)
        port[label]=list(map(tuple,df[['x','y','angle']].to_numpy()))
    receipts={}
    for label,r in port.items():
        physical=route_geometry(L,P,r)
        res=verify((n,r))
        if res[2] is None:raise AssertionError((label,path,res))
        receipts[label]=dict(v20=res,**physical)
    return dict(n=n,file=path.name,side=max(float(r['v20'][2]) for r in receipts.values()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),routes=receipts)

def certificate(P,L,q,path):
    save_candidates(path,{len(q):[tuple(repr(float(t)) for t in s) for s in q]})
    return audit_csv(P,L,path)

def blind_closed_guard(L,w):
    # If five square centers are ordered vertically in one chamber, one adjacent
    # pair has vertical distance <= (L-1)/4. No such pair can be legal.
    W=(L-w)*.5
    dy=(L-1)*.25
    cut=1.04                         # threshold in the *sum* of the x half-extents
    disk_squared=(W-cut)**2+dy**2
    # Below cut both tilts are nearly axial. Bound both types of SAT projection.
    theta=math.pi/4-math.acos(math.sqrt(2)*(cut-.5))
    p=max((W-1)+dy*math.sin(theta),dy+(W-1)*math.sin(theta))
    if not (disk_squared<1. and p<1. and W>cut):raise AssertionError((disk_squared,p))
    return dict(chamber_width=W,dy=dy,combined_half_extent_cut=cut,
        inscribed_disk_center_distance_squared_upper=disk_squared,small_tilt_abs_upper=theta,
        small_tilt_SAT_projection_upper=p,chamber_cap=4,total_cap=8)

def audit_dir(out):
    data=json.loads((out/'report.json').read_text())
    out_records=[]
    for f in data:
        for record in f['reconstruct']:
            selected=record['winner']
            if selected is None:continue
            pathname=out/selected['file']
            found=audit_csv(plaques(f['L'],f['w'],record['t']),f['L'],pathname)
            assert found['sha256']==selected['sha256']
            assert math.isclose(found['side'],selected['side'],rel_tol=0.,abs_tol=1e-14)
            out_records.append(dict(scenario=f['name'],t=record['t'],**found))
    (out/'physical_audit.json').write_text(json.dumps(out_records,indent=2)+'\n')
    print(f'independently audited {len(out_records)} witness CSVs, all four parse routes',flush=True)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--seconds',type=float,default=5.);a.add_argument('--audit-only',action='store_true');args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20_SHA
    if args.audit_only:
        audit_dir(args.out)
        return
    scenarios=[
      dict(name='planted',L=2.708,w=.515,N=5,phases=[0.,1.],bearings={5:[[0.]*4+[PHI/2]],4:[[0.]*4]}),
      dict(name='blind',L=.95*4,w=.08*.95*4,N=10,phases=[0.,1./3,2./3,1.],
           bearings={10:[[0.]*9+[PHI/2],[0.]*8+[PHI/6,-PHI/6]],9:[[0.]*9,[0.]*8+[PHI/2]],8:[[0.]*8]})
    ]
    geo=Geometry()
    report=[]
    for f in scenarios:
        L,w=f['L'],f['w']
        if f['name']=='blind':f['closed_all_bearing_guard']=blind_closed_guard(L,w)
        f['geometry']=[]
        for t in np.linspace(0.,1.,25):
            P=plaques(L,w,t);r=geo.topology(L,P)
            assert abs(r['void_area']-w*L)<2e-10
            assert abs(math.fsum(r['free_areas'])+r['void_area']-L*L)<2e-10
            f['geometry'].append(dict(t=t,anchor_poses=P.tolist(),**r))
        reconstruct=[]
        for m,t in enumerate(f['phases']):
            P=plaques(L,w,t);v=geo.topology(L,P)
            cap=sum(math.floor(a+2e-10) for a in v['free_areas'])
            rec=dict(t=t,area_bound=cap,trials=[],winner=None)
            for n,port in f['bearings'].items():
                if n>cap:continue
                for ii,ang in enumerate(port):
                    q,s=Model(L,P,ang).solve(args.seconds)
                    s.update(n=n,angles=ang)
                    print(f['name'],t,n,ii,s['status'],flush=True)
                    if q is not None:
                        s['gate']=certificate(P,L,q,args.out/f"{f['name']}_{m}_{n}_{ii}.csv")
                        rec['winner']=s['gate']
                    rec['trials'].append(s)
                    if rec['winner'] is not None:break
                if rec['winner'] is not None:break
            reconstruct.append(rec)
        f['reconstruct']=reconstruct
        report.append(f)
        (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    geo.close()
    audit_dir(args.out)
if __name__=='__main__':main()
