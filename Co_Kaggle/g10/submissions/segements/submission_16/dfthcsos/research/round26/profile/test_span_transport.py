"""Small deterministic tests for FeMoCo span-transport candidate math."""
import numpy as np
from span_transport import dual_frame,transport
from wave_profile import word_proposals
from joint_quantized import row_merit

rng=np.random.default_rng(42)
f=rng.standard_normal((7,13))
x=rng.standard_normal((4,7))@f
g=rng.standard_normal(f.shape)
q,n=dual_frame(f)
np.testing.assert_allclose(q@q.T,np.eye(len(f)),atol=2.e-15)
np.testing.assert_allclose(f@n.T,np.diag(np.diag(f@n.T)),atol=4.e-15)
d,a,_=transport(f,g,np.arange(len(g)),x)
res=rng.standard_normal((13,13));res=(res+res.T)/2
r=x.T@x-res
v=a@x
score=row_merit(d,v,v@r,np.square(a).sum(axis=1),r)
for i in range(len(f)):
    n1=n[i]+d[i]
    rest=np.delete(f,i,axis=0)
    np.testing.assert_allclose(rest@n1,0.,atol=6.e-15)
    np.testing.assert_allclose(np.linalg.norm(n1),1.,atol=2.e-15)
    y=x+np.outer(a[i],d[i]);fit=np.vstack((rest,g[i]))
    q2,_=np.linalg.qr(fit.T)
    np.testing.assert_allclose(y@(q2@q2.T),y,atol=1.e-14)
    direct=np.linalg.norm(y.T@y-res)**2-np.linalg.norm(r)**2
    np.testing.assert_allclose(score[i],direct,rtol=2.e-14,atol=2.e-11)
w=rng.integers(0,128,size=(7,8));dc=rng.standard_normal(w.shape);gg=rng.standard_normal(w.shape)
c=word_proposals(w,dc,gg,128,True)
assert len(c)>len(word_proposals(w,dc,gg,128,False))
assert len({s.tobytes() for s,_ in c})==len(c)
assert all((s.min()>=0 and s.max()<128) and not np.array_equal(s,w) for s,_ in c)
print("PASS: span normal duals, realizable transported weights, exact chemistry changes, finite proposal validity")

# Check derivative chain after changing to scaled integer-bin coordinates.
from profiled_angles import profile
from quantized_pursuit import PairBasis
p=PairBasis(8); edges=np.array([(0,i) for i in range(1,8)])
b,c=6,3
base=rng.standard_normal((b,len(edges)))*.32
scale=rng.uniform(.38,2.4,size=base.shape)
curve=rng.uniform(1.e-3,1.,size=base.shape)
h=np.pi/64
z=rng.standard_normal(base.shape)*.45
direction=rng.standard_normal(base.shape)
a=rng.standard_normal((p.n*(p.n+1)//2,10))
R=a@a.T
val=lambda state: profile(base+h*scale*state,R,p,edges,c,.30,curve,h)
x0,g0=val(z)
dt=1.e-6
fd=(val(z+dt*direction)[0]-val(z-dt*direction)[0])/(2*dt)
np.testing.assert_allclose(fd,np.vdot(g0,h*scale*direction),rtol=4.e-7,atol=2.e-5)
print("PASS: exact profiled derivative in the metric-scaled lattice coordinates")
