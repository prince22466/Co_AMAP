"""Pure local correspondence check; no donor scan, optimization, or writes."""
import math
from fractions import Fraction as F
import numpy as np
from scipy.spatial import cKDTree
from ..ultra_318.strike import verts,sat_pairs

U=(.5,1.5,2.5,3.5)
def stencil(alpha):
    H=F(1,2);a=F(alpha)
    if not 0<a<1:raise ValueError('post must be in the open fractional phase interval')
    hold=[(H,F(5,2)),(H,F(7,2)),(F(3,2),F(5,2)),(F(5,2),F(5,2)),(F(3,2)+a,F(3,2))]
    old_a=[(F(3,2),F(7,2)),(F(5,2),F(7,2)),(F(7,2),F(5,2)),(F(7,2),F(7,2))]
    old_b=[(H+a+i,H) for i in range(3)]+[(H+a,F(3,2)),(F(5,2)+a,F(3,2))]
    new_a=[(H+i,H) for i in range(4)]+[(H,F(3,2))]
    new_b=[(F(7,2),H+i) for i in range(1,4)]+[(F(3,2),F(7,2)),(F(5,2),F(7,2))]
    collar=[(H+i,H+j) for i in range(-1,5) for j in range(-1,5)
            if i in (-1,4) or j in (-1,4)]
    return hold,old_a,old_b,new_a,new_b,collar

def correspondence(rows, *, origin, alpha, bearing=0.,
                   reflected=False, spacing=1., require_collar=True,
                   pose_tolerance=2.e-8, clearance=1.e-9):
    """Match one caller-specified aperture and check proposed replacement.
    
    rows are full unchanged source strings or numeric (x,y,angle)
    records, angles in radians. Identification uses pose_tolerance,
    but all replacement collisions are checked against the actual
    unchanged values, not snapped substitutes. This function returns
    a guarded geometric correspondence, not an evaluator release.
    """
    if spacing<=0:raise ValueError('positive spacing required')
    h,a,b,p,q,e=stencil(alpha)
    C=np.asarray(rows,float)
    if C.ndim!=2 or C.shape[1]!=3 or not len(C):return None
    c,s=math.cos(bearing),math.sin(bearing)
    Q=np.array([[c,s],[-s,c]]);D=np.asarray(origin,float)
    def world(Z):
        X=np.asarray(Z,float)
        if reflected:X[:,0]*=-1
        return X*spacing@Q+D
    def find(Z):
        ids=[]
        for p in world(Z):
            I=np.flatnonzero(np.max(abs(C[:,:2]-p),axis=1)<=pose_tolerance)
            I=[i for i in I if abs((C[i,2]-bearing+math.pi/4)%(math.pi/2)-math.pi/4)<=pose_tolerance]
            if len(I)!=1:return None
            ids.append(int(I[0]))
        return ids
    fixed=find(h+(e if require_collar else []));old=find(a+b)
    if fixed is None or old is None or len(set(fixed+old))!=len(fixed+old):return None
    A=np.c_[world(p+q),np.full(10,bearing)]
    V=verts(C).reshape(-1,2);T=verts(A).reshape(-1,2)
    if not (np.all(T.min(axis=0)>V.min(axis=0)+clearance) and np.all(T.max(axis=0)<V.max(axis=0)-clearance)):return None
    rm=set(old);R=C[[i for i in range(len(C)) if i not in rm]]
    B=np.r_[A,R]
    near=cKDTree(A[:,:2]).query_ball_tree(cKDTree(B[:,:2]),math.sqrt(2)+clearance)
    neighbors=[(u,v) for u,items in enumerate(near) for v in items if u!=v]
    if neighbors:
        i,j=zip(*neighbors)
        gap=float(sat_pairs(A,B,np.asarray(i),np.asarray(j)).min())
        if gap<=clearance:return None
    else:gap=None
    return dict(removal_ids=old,protected_ids=fixed,added=A.tolist(),sat_gap=gap,
                prospective_count=len(C)+1,verification='geometric correspondence; official release gate still required')
