"""Small independent oracles for the frozen projection and energy bounds."""
import numpy as np
from trim_witness import projection
from rotated_channels import rotate
from energy_direction import fit

r=np.random.default_rng(108)
z=r.normal(size=(8,8))
h=z+z.T
plane=np.eye(8)[:3]
q=plane.T@plane
f=projection(h,plane)
np.testing.assert_allclose(f["lower_Ha"]+f["floating_slack_Ha"],np.linalg.norm(h-q@h@q),rtol=1.e-13)
assert projection(h,np.eye(8))["lower_Ha"]==0.

x=r.normal(size=(20,5))
y,obj=rotate(x,8,.35)
np.testing.assert_allclose(y@y.T,x@x.T,rtol=1.e-12,atol=1.e-13)
assert obj[-1]>=obj[0]

m=r.normal(size=(4,4));h0=m+m.T
w=r.normal(size=(6,7));ab=np.abs(w).sum(axis=0); ss=w.sum(axis=0)
a=r.normal(size=(7,4,4));A=(a+a.transpose(0,2,1))*.5
p=np.linalg.qr(r.normal(size=(4,4)))[0][:,:2]
p=p@p.T
cst=-1.52
glo=cst-2*np.sum(p*h0)-2*np.sum((A*p).sum(axis=(1,2))**2)
lo2=-cst+.5*np.sum(ab*ab-ss*ss)
for v in r.normal(size=(200,7)):
 h=h0-np.einsum("a,apq->pq",v,A)
 ev=np.linalg.eigvalsh(h)
 g=cst+np.sum(np.abs(ev)-ev)+.5*v@v
 lam=np.abs(ev).sum()+.25*np.sum((ab+np.abs(v+ss))**2)
 assert g>=glo-1.e-13 and 2*lam-g>=lo2-1.e-13

features=r.normal(size=(4,5,14));w0=r.normal(size=(4,5,3))*.1
hh=r.normal(size=(12,14));target=hh.T@hh
v=r.normal(size=14);v/=np.linalg.norm(v)
for weight in (0.,4.,64.):
 ww,tr=fit(target,features,w0,v,weight,4)
 result=ww.transpose(0,2,1)@features
 aa=result.reshape(-1,14)
 np.testing.assert_allclose(np.linalg.norm(target-aa.T@aa),tr[-1][0],rtol=1e-12)
 assert tr[-1][2]<=tr[0][2]
print("PASS: fixed span, orthogonal Gram rotation, 200 certified offset inequalities, and 3 weighted block refits")
