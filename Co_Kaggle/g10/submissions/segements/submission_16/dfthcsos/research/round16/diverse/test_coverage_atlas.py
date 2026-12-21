import numpy as np
from quantized_pursuit import PairBasis
from polar_atlas import optimize as reference
from coverage_atlas import optimize

p=PairBasis(6)
k=len(p.i)
rng=np.random.default_rng(42)
g=rng.standard_normal((k,k))
target=g.T@g
a,t=reference(target,p,4,5,3,2,"forest",4)
b,u=optimize(target,p,4,5,3,2,4,0)
for (sa,za),(sb,zb) in zip(a,b):
    np.testing.assert_array_equal(sa,sb)
    np.testing.assert_allclose(za.T@za,zb.T@zb,rtol=0.,atol=2e-13)
np.testing.assert_equal([x["error_2_ha"] for x in t],[x["error_2_ha"] for x in u])
_,v=optimize(target,p,4,5,3,2,4,100.)
assert all(x["coverage_objective"]>=y["coverage_objective"]-1e-8 for x,y in zip(v,v[1:]))
_,z=optimize(target,p,4,5,3,2,4,100.,.5)
assert all(x["coverage_objective"]>=y["coverage_objective"]-1e-8 for x,y in zip(z,z[1:]))
print("PASS: zero-price parity and monotone direction/pair coverage objectives")
