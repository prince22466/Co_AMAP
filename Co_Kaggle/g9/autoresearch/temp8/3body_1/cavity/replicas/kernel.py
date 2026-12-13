from pathlib import Path
import numpy as np,ctypes as C
A=C.c_void_p;I=C.c_int;D=C.c_double;P=np.pi
def getlib(o):
 lib=C.CDLL(str((o/'tile.so').resolve()));lib.testpair.argtypes=[A,A];lib.testpair.restype=D;lib.testrigid.argtypes=[A,A];lib.testrigid.restype=None;lib.iterate.argtypes=[A,I,D,I,D,I,D,A,A,A,I];lib.iterate.restype=None;return lib
def pair(lib,z):
 z=np.ascontiguousarray(z,dtype=float);out=np.empty_like(z);d=lib.testpair(z.ctypes.data,out.ctypes.data);return d,out
def kernel(lib,q,H,mode,steps,beta=.65,tol=4e-9):
 q=np.ascontiguousarray(q,dtype=float);u=np.empty_like(q);stats=np.zeros(11);trace=np.zeros((steps//128+4,6));lib.iterate(q.ctypes.data,len(q),H,mode,beta,steps,tol,u.ctypes.data,stats.ctypes.data,trace.ctypes.data,len(trace));return u,stats,trace[:int(stats[9])]
def V(a):
 t=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]]);c=np.cos(a);s=np.sin(a);return t@np.array([[c,s],[-s,c]])
def pressure(lib,q,H,start,portion,steps):
 lib.iterate_schedule.argtypes=[A,I,D,D,D,I,D,I,D,A,A,A,I];lib.iterate_schedule.restype=None
 q=np.ascontiguousarray(q,dtype=float);u=np.empty_like(q);stats=np.zeros(11);trace=np.zeros((steps//128+4,6));lib.iterate_schedule(q.ctypes.data,len(q),H,start,portion,1,.65,steps,-1.,u.ctypes.data,stats.ctypes.data,trace.ctypes.data,len(trace));return u,stats,trace[:int(stats[9])]
