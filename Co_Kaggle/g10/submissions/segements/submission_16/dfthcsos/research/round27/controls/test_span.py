"""Small independent finite differences and projection-energy checks."""
import numpy as np
from scipy.linalg import qr,norm
from quantized_pursuit import PairBasis
from physical_span import exact_span,model
rng=np.random.default_rng(42)
pair=PairBasis(6); n=len(pair.i)
v=qr(rng.normal(size=(n,n)),mode="economic")[0][:,:13]
C=rng.normal(size=(13,5)); y=rng.normal(size=(13,13));D=.5*(y+y.T)
Kc=2*C@C.T
u=rng.normal(size=(5,pair.n));u/=np.linalg.norm(u,axis=1)[:,None]
w=rng.normal(size=u.shape);w/=norm(w)
base=2*norm(C)**2+norm(D)**2
diff=1.e-6
for mode in ("trace","exact"):
    L,g=model(u,pair,v,Kc,D,mode)
    num=(model(u+diff*w,pair,v,Kc,D,mode)[0]-model(u-diff*w,pair,v,Kc,D,mode)[0])/(2*diff)
    np.testing.assert_allclose(np.vdot(g,w),num,rtol=3.e-7,atol=2.e-8)
    if mode=="exact":
        f,_=exact_span(u,pair,v,C,D)
        np.testing.assert_allclose(f*f,L+base,rtol=1.e-12)
print("PASS: Grassmann physical-ray gradient and exact residual identity")
