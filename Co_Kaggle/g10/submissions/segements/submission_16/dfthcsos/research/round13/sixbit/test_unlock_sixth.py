"""Small molecular oracle for exact localized re-fit and embedding."""
import numpy as np
from quantized_pursuit import PairBasis
from unlock_sixth import orbit, evaluate_move, refit
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

rng=np.random.default_rng(62591)
n=3;b=3;r=3
edges=np.array([[0,1],[1,2]])
pair=PairBasis(n)
a=2*rng.integers(0,32,(n+b*r,n-1),dtype=np.int64)
w=rng.normal(size=(r,b,12))
u=orbit(a[n:],edges).reshape(r,b,n)
f=pair.feature(u)
x=w.transpose(0,2,1)@f
y=rng.normal(size=(13,f.shape[-1]))
t=y.T@y
res=t-sum(z.T@z for z in x)
np.testing.assert_array_equal(orbit(a,edges),reconstruct_u_vectors((a//2)/16,edges))
old=res.copy()
tmp=a.copy(); tmp[[n,n+2*b],1]^=1
assert np.array_equal(tmp&62,a)
groups=[0,2]
x2=x.copy()
w2,xx=evaluate_move(tmp,w,x,res,groups,pair,edges,b)
for k,z in zip(groups,xx):x2[k]=z
np.testing.assert_allclose(res,t-sum(z.T@z for z in x2),rtol=0,atol=2e-12)
assert not np.array_equal(old,res)
res=old.copy()
refit(a,w,x,res,[0,1,2],pair,edges,b)
np.testing.assert_allclose(res,t-sum(z.T@z for z in x),rtol=0,atol=2e-12)
assert np.linalg.norm(res)<=np.linalg.norm(old)+1e-12
print("PASS: localized transaction matches explicit molecular residual; held-angle PSD refit monotone.")
