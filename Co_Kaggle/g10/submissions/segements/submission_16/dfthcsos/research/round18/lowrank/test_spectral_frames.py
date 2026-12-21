import numpy as np
from quantized_pursuit import PairBasis, fit_block
from spectral_frames import polarization, chart_fit, optimize_clusters
rng=np.random.default_rng(42)
p=PairBasis(7)
axes=np.linalg.qr(rng.standard_normal((7,3)))[0]
f=p.feature(polarization(axes))
v=np.arange(1.,10.).reshape(3,3)
v=v+v.T
a=axes@v@axes.T
x=a[p.i,p.j]*p.d
w=np.linalg.lstsq(f.T,x,rcond=None)[0]
np.testing.assert_allclose(f.T@w,x,atol=1.e-13)
ff=np.stack([f,p.feature(polarization(axes[:,::-1]))])
t=f.T@np.diag(np.arange(1.,7.))@f
ww,trace,x=chart_fit(t,ff,3,3)
res=t.copy()
for _ in range(3):
    runs=[]
    for g in range(2):
        _,_,z=fit_block(res,ff[g],3)
        runs.append(z)
        res-=z.T@z
    break
np.testing.assert_allclose(trace[0],np.linalg.norm(res),atol=1.e-12)
assert trace[-1]<=trace[0]+1e-10
d=np.array([[1.,0.],[.99,.01],[0.,1.],[.01,.99]])
g=optimize_clusters(d,(2,2),np.ones(4))
np.testing.assert_array_equal(g,np.array([[0,1],[2,3]]))
print("PASS: complete polarization span, compressed cyclic update, and balanced density partition")
