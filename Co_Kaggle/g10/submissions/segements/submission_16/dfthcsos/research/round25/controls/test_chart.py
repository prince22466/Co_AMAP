"""Small charts, packed pivots and matched molecular-fit controls."""
import numpy as np
from scipy.linalg import norm
from quantized_pursuit import PairBasis,quantize
from shared_chart import candidate_trees,refit
from split_charts import select

rng=np.random.default_rng(42)
n=8;pair=PairBasis(n)
u=rng.normal(size=(3,5,n));u/=np.linalg.norm(u,axis=-1,keepdims=True)
w=rng.normal(size=(3,5,3))
one=np.linalg.qr(rng.normal(size=(n,n)))[0]
original=np.array([(0,1),(0,2),(1,3),(1,4),(2,5),(3,6),(4,7)])
for name,edges in candidate_trees(original,u,w,one,20261221).items():
    assert len(edges)==n-1 and set(edges[:,1])==set(range(1,n)),name
    seen={0}
    for p,c in edges:
        assert p in seen and c not in seen;seen.add(c)
    words,rec=quantize(u.reshape(-1,n),edges,28)
    assert np.max(np.abs(rec-u.reshape(-1,n)))<4.e-8,name
    assert np.max(np.abs(np.linalg.norm(rec,axis=-1)-1))<1.e-12
f=pair.feature(u)
x=(w.transpose(0,2,1)@f).reshape(-1,len(pair.i))
q=x.T@x
fit,tr=refit(q,pair,u,w,2)
assert np.max(tr)<1.e-9
v=rng.normal(size=(17,len(pair.i)))
p=select(12,v,v[:5])
assert len(p)==len(set(p))==12
assert set(range(5)).issubset(p)
print("PASS: rooted chart validity and reconstruction for 20 designs; exact packed refit and 12 distinct pivots")

from lattice_adam import forward, backward
th=rng.normal(size=(4,n-1)); gh=rng.normal(size=(4,n))
vv, cache=forward(th,original,n); deriv=backward(gh,cache,original)
test=rng.normal(size=th.shape); eps=5.e-7
right=forward(th+eps*test,original,n)[0]
left=forward(th-eps*test,original,n)[0]
np.testing.assert_allclose(np.vdot(gh,right-left)/(2*eps),np.vdot(deriv,test),atol=2.e-8)
print("PASS: simultaneous angle-tape adjoints match central finite differences")
