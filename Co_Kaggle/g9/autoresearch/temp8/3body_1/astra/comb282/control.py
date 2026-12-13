import numpy as np, math
from scipy.spatial import ConvexHull
from scipy.optimize import linprog

def poses(x,y,a,hand):
 c,s=math.cos(a),math.sin(a);u=(np.arange(4)-1.5)*1.000004;v=(np.arange(4)%2-.5)*1.000004*hand
 return np.c_[x+c*u-s*v,y+s*u+c*v,np.repeat(a,4)]
def hull(p):
 c,s=np.cos(p[0,2]),np.sin(p[0,2]);R=np.array([[c,-s],[s,c]]);cs=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
 return ConvexHull((p[:,:2,None]+(cs@R.T).T).transpose(0,2,1).reshape(-1,2))
def inside(p,h):return max(min(-(h.equations[:,:2]@u+h.equations[:,2])) for u in p[:,:2])
def margin(p,q):
 a=p[0,2];b=q[0,2];D=p[:,:2,None]-q[:,:2].T[None,:,:];D=D.transpose(0,2,1);u=np.array([[np.cos(w),np.sin(w)] for w in [a,a+np.pi/2,b,b+np.pi/2]]);r=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)));return (np.abs(D@u.T).max(2)-r).min()
if __name__=='__main__':
 # The same widening and +/-0.015 local orientations as real profile 3.
 p=poses(0,0,.095-.015,-1);q=poses(0,0,.095+.015,1)
 for t in (p,q):t[:,:2]*=1.080004/1.000004
 ma=margin(p,q);dep=min(inside(q,hull(p)),inside(p,hull(q)));print('SAT margin',ma,'mutual max-center penetration into opposite convex hull',dep)
 if not ma>.01 or not dep>.45:raise ValueError('control failed')
 np.savetxt('toy.csv',np.r_[p,q],delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
