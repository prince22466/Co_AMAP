"""Same pose generator and release gates, bounded deterministic branch-and-bound replacing the slow pair-edge LP."""
import argparse,ctypes as C
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from . import multi_exchange as work
native=C.CDLL(str(Path(__file__).with_name('clique.so').resolve())).solve
iptr=np.ctypeslib.ndpointer(np.int32,flags='CONTIGUOUS')
native.argtypes=[C.c_int,C.c_int,C.c_int,iptr,iptr,C.c_int,iptr,iptr];native.restype=C.c_int
def choose(p,loss,tau,k,seconds):
    if len(p)==0:return None,dict(pool=0,count=0)
    # Choose lower fixed-region overlap first; position ordering among equal values is deterministic.
    perm=np.argsort(-loss,kind='stable')
    p=p[perm];loss=loss[perm]
    i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T
    m=work.gap_pairs(p[i],p[j]) < -tau-2e-7
    i,j=np.array(i[m],np.int32),np.array(j[m],np.int32)
    pos=np.empty(len(p),dtype=np.int32);info=np.empty(2,dtype=np.int32)
    # More than 1.5e5 backtracks is a deliberate bounded miss, not proof.
    c=native(len(p),k,len(i),i,j,150000,pos,info)
    if c<0:raise ValueError(len(p))
    return p[pos[:c]],dict(pool=len(p),edges=len(i),status=int(info[0]),nodes=int(info[1]),count=c,maximum_closed=bool(not info[0] and c<k),upper=c if not info[0] and c<k else None)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--input',default='submission_13.csv')
    a.add_argument('--out',required=True)
    a.add_argument('--side',type=float,default=8.99975)
    a.add_argument('--trials',type=int,default=6)
    a.add_argument('--refinements',type=int,default=10)
    work.choose=choose
    work.run(a.parse_args())
