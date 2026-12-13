from kernel import *
import sys,json
from scipy.optimize import minimize_scalar
def overlap(z):
 a,b=z;direc=[]
 for q in z:
  i,j=np.triu_indices(4,1);u=q[i]-q[j];u=np.c_[u[:,1],-u[:,0]];u=u[np.linalg.norm(u,axis=1)>1e-10];direc.extend(u/np.linalg.norm(u,axis=1)[:,None])
 U=np.asarray(direc).T
 if not U.size:return 0
 return float(np.maximum((b@U).min(0)-(a@U).max(0),(a@U).min(0)-(b@U).max(0)).max())
def phi(z,ang):
 ang=np.atleast_1d(ang);U=np.array([np.cos(ang),np.sin(ang)]);a,b=z@U;lo=np.minimum(a.min(0),b.min(0));hi=np.maximum(a.max(0),b.max(0))
 for _ in range(52):
  t=(lo+hi)/2;neg=np.maximum(a-t,0).sum(0)-np.maximum(t-b,0).sum(0)>0;lo=np.where(neg,t,lo);hi=np.where(neg,hi,t)
 t=(lo+hi)/2;return (np.maximum(a-t,0)**2+np.maximum(t-b,0)**2).sum(0)
def main(o):
 l=getlib(o);r=np.random.default_rng(5011);cases=[];h=2*P/360
 for k in range(52):
  if k==0:z=np.array([V(0),V(0)+[.8,.15]])
  elif k==1:z=np.array([V(0),V(P/4)])
  elif k==2:z=np.array([V(0),V(P/4)+[2,0]])
  else:z=np.array([V(r.uniform(-2,2)),V(r.uniform(-2,2))+r.uniform(-1,1,2)])+r.normal(0,.32,(2,4,2))
  f,out=pair(l,z);sep=overlap(out);cost=float(np.sum((out-z)**2));angles=np.arange(360)*h;vals=phi(z,angles);mini=np.flatnonzero((vals<=np.roll(vals,1))&(vals<=np.roll(vals,-1)))
  if vals.min()<1e-17:fref=0.
  else:fref=min(float(minimize_scalar(lambda t:float(phi(z,t)[0]),bounds=(angles[i]-h,angles[i]+h),method='bounded',options={'xatol':1e-11}).fun) for i in mini)
  zp=z[:,[2,0,3,1]][::-1,:,:]+[28.5,-24.25];fp,_=pair(l,zp);cases.append([f,fref,cost,sep,fp]);assert sep>=-4e-9 and abs(cost-f)<1e-9 and abs(fp-f)<1e-8 and abs(fref-f)<2e-8,(k,cases[-1])
 rays=[]
 for k in range(40):
  x=np.ascontiguousarray(r.uniform(-5,5,(4,2)));pa=np.zeros(3);l.testrigid(x.ctypes.data,pa.ctypes.data);e=((V(pa[2])+pa[:2]-x)**2).sum();xx=x-x.mean(0);ff=lambda a:float(((V(a)-xx)**2).sum());angles=np.arange(48)*P/24;v=np.array([ff(a) for a in angles]);ti=v.argmin();ans=minimize_scalar(ff,bounds=(angles[ti]-P/24,angles[ti]+P/24),method='bounded');rays.append(abs(e-ans.fun));assert abs(e-ans.fun)<1e-8
 a=np.array(cases);v=dict(actual_pairs=len(a),independent_max_cost_difference=float(max(abs(a[:,0]-a[:,1]))),worst_output_SAT_separation=float(a[:,3].min()),objective_self_error=float(max(abs(a[:,0]-a[:,2]))),symmetry_max_cost_difference=float(max(abs(a[:,0]-a[:,4]))),rigid_checks=len(rays),rigid_max_cost_difference=float(max(rays)),tested_pairs=cases);(o/'projector.json').write_text(json.dumps(v,indent=2));print({k:v for k,v in v.items() if k!='tested_pairs'})
if __name__=='__main__':main(Path(sys.argv[1]))
