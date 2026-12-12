from pathlib import Path
import numpy as np,ctypes as C,sys,json,math,hashlib
A=C.c_void_p;I=C.c_int;D=C.c_double;U=C.c_uint64;P=np.pi
def get(o):
 l=C.CDLL(str((o/'lift.so').resolve()));l.teststep.argtypes=[A,I,I,D,D,I,D,D,A];l.teststep.restype=None;l.run.argtypes=[A,I,U,I,I,A,A,A,I];l.run.restype=None;return l
def step(l,q,i,O,d,cap,H):
 q=np.ascontiguousarray(q,dtype=np.float64);u=np.zeros(6);l.teststep(q.ctypes.data,len(q),i,*O,d,cap,H,u.ctypes.data);return u
def move(q,O,t):
 c,s=np.cos(t),np.sin(t);return np.r_[O+(q[:2]-O)@np.array([[c,s],[-s,c]]),q[2]+t]
def viol(q,H):
 # independent SAT geometry with NumPy vertex projections, no C++ step logic
 u=np.stack([np.cos(q[:,2]),np.sin(q[:,2])],axis=1);v=np.c_[-u[:,1],u[:,0]];pos=q[:,:2,None]+.5*(u[:,:,None]*[-1,1,1,-1]+v[:,:,None]*[-1,-1,1,1])
 err=abs(pos).max()-H/2
 for i in range(len(q)):
  for j in range(i):
   axes=np.stack([u[i],v[i],u[j],v[j]]);aa=axes@pos[i];bb=axes@pos[j];err=max(err,min(np.minimum(aa.max(1)-bb.min(1),bb.max(1)-aa.min(1))))
 return err
def main(o):
 l=get(o);O=np.array([0.,-4.]);a=np.array([.8,.15,.13]);e=[.12,.10];station=[a.copy()]
 for k in range(2):
  b=move(station[-1],O,e[k]);u=np.r_[np.cos(b[2]),np.sin(b[2])];b[:2]-=u;station.append(b)
 q=np.asarray(station);base=q.copy();logs=[]
 for i,rate in enumerate(e+[.081]):
  z=step(l,q,i,O,1,.081 if i==2 else .25,12.);assert abs(z[0]-rate)<1e-8 and int(z[1])==([1,2,-2][i]) and z[3],(i,z)
  ck=[]
  for t in np.linspace(0,z[2],101):
   w=q.copy();w[i]=move(q[i],O,t);ck.append(float(viol(w,12.)))
  assert max(ck)<2e-13,(i,max(ck));logs.append(dict(i=i,predicted=rate,analytic=z.tolist(),sampled_path_max_violation=max(ck)));q[i]=move(q[i],O,z[2])
 # independent dense search for true entry; 120 random incoming rotational proposals on 2 and 3 squares
 r=np.random.default_rng(591);cases=[];mismatches=0
 for k in range(120):
  i=0;n=2+(k%2);p=np.c_[np.array([[0,0],[1.21,.05],[-1.28,-.05]])[:n]+r.normal(0,.045,(n,2)),r.uniform(-.2,.2,n)]
  if viol(p,6.)>-1e-7:continue
  oo=r.uniform(-3.,3.,2);d=1 if r.random()<.5 else -1;cap=.26
  z=step(l,p,0,oo,d,cap,6.);tt=np.linspace(0,cap,121);V=[]
  for t in tt:
   qq=p.copy();qq[i]=move(p[i],oo,d*t);V.append(viol(qq,6.))
  first=next((k for k,a in enumerate(V) if a>2e-10),None)
  if first is None:agree=z[0]>=cap-1e-11
  else:agree=tt[first-1]-1e-12<=z[0]<=tt[first]+1e-12
  mismatches+=not agree;cases.append(dict(k=k,event=z.tolist(),first_positive_grid=None if first is None else tt[first],agree=bool(agree)))
 assert not mismatches and len(cases)>100 and sum(k['first_positive_grid'] is not None for k in cases)>30
 # matched fixed active-start-only control: same 3 search calls constantly re-activating first tile.
 ctrl=base.copy()
 for i in range(3):
  z=step(l,ctrl,0,O,1,.25,12.);assert z[3];ctrl[0]=move(ctrl[0],O,z[2])
 out=dict(planted=logs,guided_final=q.tolist(),control_final=ctrl.tolist(),guided_third_angle_delta=float(q[2,2]-base[2,2]),control_third_angle_delta=float(ctrl[2,2]-base[2,2]),random_valid=len(cases),random_hits=sum(k['first_positive_grid'] is not None for k in cases),random_mismatches=mismatches,cases=cases)
 (o/'fixture.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k not in ['cases','control_final','guided_final']})
if __name__=='__main__':main(Path(sys.argv[1]))
