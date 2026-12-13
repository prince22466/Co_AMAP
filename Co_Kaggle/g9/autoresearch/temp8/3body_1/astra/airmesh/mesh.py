"""Constrained Delaunay on the empty polygon only. No added vertices."""
import ctypes as C, ctypes.util,math
from collections import Counter
import numpy as np
p=C.c_void_p;I=C.c_int;d=C.c_double;pp=C.POINTER(d);S=C.c_char_p
lib=C.CDLL(ctypes.util.find_library('geos_c'))
def fn(n,r,*a):
 f=getattr(lib,n);f.argtypes=list(a);f.restype=r;return f
ctx=fn('GEOS_init_r',p)();new=fn('GEOSWKTReader_create_r',p,p)(ctx);read=fn('GEOSWKTReader_read_r',p,p,p,S);tri=fn('GEOSConstrainedDelaunayTriangulation_r',p,p,p);destroy=fn('GEOSGeom_destroy_r',None,p,p);ng=fn('GEOSGetNumGeometries_r',I,p,p);ge=fn('GEOSGetGeometryN_r',p,p,p,I);ring=fn('GEOSGetExteriorRing_r',p,p,p);seq=fn('GEOSGeom_getCoordSeq_r',p,p,p);getx=fn('GEOSCoordSeq_getX_r',I,p,p,C.c_uint,pp);gety=fn('GEOSCoordSeq_getY_r',I,p,p,C.c_uint,pp)
corn=np.array([-.5-.5j,.5-.5j,.5+.5j,-.5+.5j]);bound=corn.copy()
def pts(q,L):
 z=(q[:,0]+1j*q[:,1])[:,None]+corn[None,:]*np.exp(1j*q[:,2,None]);return np.r_[bound*L,z.ravel()]
def det(v,T):
 a,b,c=v[T].T;return np.imag((b-a).conj()*(c-a))
def valid_topology(T,n):
 # After filling holes there is a CCW triangulated disk, exactly one oriented
 # outer boundary, and opposite interior-edge incidences with no extra vertices.
 TF=np.vstack([T,*[np.array([[v,v+1,v+2],[v,v+2,v+3]])for v in range(4,4+4*n,4)]])
 Cn=Counter((int(a),int(b))for f in TF for a,b in zip(f,np.roll(f,-1)));outer={(0,1),(1,2),(2,3),(3,0)}
 if len(T)!=6*n+2 or set(TF.ravel())!=set(range(4+4*n))or any(t!=1 for t in Cn.values()) or {ab for ab in Cn if ab[::-1]not in Cn}!=outer:raise ValueError('not an oriented full mesh')
def cdt(q,L):
 V=pts(q,L);m=len(q);look={(float(v.real),float(v.imag)):i for i,v in enumerate(V)}
 def ringw(z):return '('+','.join(f'{v.real:.17g} {v.imag:.17g}'for v in [*z,z[0]])+')'
 w='POLYGON ('+','.join([ringw(V[:4]),*[ringw(V[a:a+4][::-1])for a in range(4,len(V),4)]])+')';g=read(ctx,new,w.encode());t=tri(ctx,g)
 if not t:destroy(ctx,g);raise ValueError('not a valid mesh domain')
 ss=[]
 try:
  for i in range(ng(ctx,t)):
   z=seq(ctx,ring(ctx,ge(ctx,t,i)));ids=[]
   for ix in range(3):
    x=d();y=d();getx(ctx,z,ix,C.byref(x));gety(ctx,z,ix,C.byref(y));ids.append(look[(x.value,y.value)])
   ss.append(ids)
 finally:destroy(ctx,t);destroy(ctx,g)
 T=np.array(ss);neg=det(V,T)<0;T[neg]=T[neg][:,[0,2,1]];T=np.array(sorted(tuple(np.roll(z,-int(np.argmin(z))))for z in T));valid_topology(T,m)
 if np.min(det(V,T))<=0:raise ValueError('zero area')
 return T
def micro():
 L=3.8;r=1.05
 qs=[np.array([[r*math.cos(a),r*math.sin(a),0.],[-r*math.cos(a),-r*math.sin(a),0.]])for a in np.linspace(0,math.pi,65)];T0=cdt(qs[0],L);lp=[];lr=[];families=set();physical=[]
 for q in qs:
  v=pts(q,L);T=cdt(q,L);families.add(T.tobytes());lp.append(float(min(det(v,T0))));lr.append(float(min(det(v,T))));physical.append(float(max(abs(q[0,:2]-q[1,:2]))-1))
 if min(lr)<=0 or min(lp)>=0 or min(physical)<=0:raise ValueError('motion control')
 return dict(frames=len(qs),distinct_air_meshes=len(families),fixed_lowest_oriented_double_area=min(lp),remeshed_lowest_oriented_double_area=min(lr),sampled_physical_SAT_clearance_min=min(physical),continuous_analytic_clearance_lower=r*math.sqrt(2)-1)
if __name__=='__main__':print(micro())
