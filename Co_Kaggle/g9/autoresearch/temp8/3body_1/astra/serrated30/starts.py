"""Generate integer starting topologies using mark-disjoint nonconvex modules, never archived coordinates."""
import sys,json,itertools,warnings
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
def starts(count=10):
 marks=[];cols=[]
 for ix,iy,turn,side in itertools.product(range(1,6),range(1,6),range(4),[-.5,.5]):
    th=turn*np.pi/2;R=np.rint([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    pat=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5],[1.5,side]])@R.T+[ix,iy]
    ij=np.floor(pat).astype(int)
    if np.min(ij)<0 or np.max(ij)>5:continue
    occ=np.zeros((6,6),int);occ[tuple(ij.T)]=1
    marks.append([ix,iy,th,side]);cols.append(occ)
 arr=np.array(cols);A=np.r_[arr.reshape(len(arr),36).T,arr.sum(1).T,arr.sum(2).T,np.ones((1,len(arr)))];upper=np.r_[np.ones(36),np.full(12,5),6];lower=np.r_[np.zeros(36),np.full(12,5),6];seeds=[]
 for k in range(count):
    rng=np.random.default_rng(9874+k);r=milp(rng.random(len(marks)),integrality=np.ones(len(marks)),bounds=Bounds(0,1),constraints=LinearConstraint(A,lower,upper),options={'threads':1,'time_limit':1.5,'random_seed':k})
    if r.x is None:continue
    ii=np.flatnonzero(r.x>.5)
    if len(ii)!=6:continue
    occ=arr[ii].sum(0);assert np.max(occ)==1 and (occ.sum(0)==5).all() and (occ.sum(1)==5).all()
    seeds.append(dict(key=k,modules=np.array(marks)[ii].tolist(),holes=np.argwhere(occ==0).tolist()))
 return seeds
if __name__=='__main__':v=starts(int(sys.argv[1]));open('seeds.json','w').write(json.dumps(v,indent=2)+'\n');print(len(v),v[:1],flush=True)
