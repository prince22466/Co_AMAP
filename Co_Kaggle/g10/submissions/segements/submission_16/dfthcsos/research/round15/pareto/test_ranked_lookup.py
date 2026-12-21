"""Small oracle for projected low-rank recomputation and dispatch key."""
import numpy as np
from quantized_pursuit import PairBasis, fit_block
from ranked_lookup import make_proposal,choose_key,single_row_surrogate

rng=np.random.default_rng(864290)
pair=PairBasis(7)
components=rng.normal(size=(11,28))
res=components.T@components
before=rng.normal(size=(4,28)); after=rng.normal(size=(3,28))
vec=rng.normal(size=(5,7));vec/=np.linalg.norm(vec,axis=1)[:,None]
fake=np.zeros((len(vec),6),int)
p=make_proposal(1,"synthetic",fake,vec,res,pair)
g,w,x=p.solve(3)
eg,ew,ex=fit_block(res,pair.feature(vec),3)
np.testing.assert_allclose(g,eg,atol=1e-10)
np.testing.assert_allclose(x.T@x,ex.T@ex,atol=1e-10)
p.apply_delta(before,after)
g,w,x=p.solve(3)
eg,ew,ex=fit_block(res+before.T@before-after.T@after,pair.feature(vec),3)
np.testing.assert_allclose(g,eg,atol=1e-10)
np.testing.assert_allclose(x.T@x,ex.T@ex,atol=1e-10)
f=pair.feature(vec)
w=rng.normal(size=(len(vec),3)); x=w.T@f
delta=rng.normal(size=f.shape)*0.1
est=single_row_surrogate(delta,w,x,res)
for row, dd in enumerate(delta):
    nx=x+w[row,:,None]*dd
    corr=nx.T@nx-x.T@x
    exact=2*np.vdot(corr,res)-np.vdot(corr,corr)
    np.testing.assert_allclose(est[row],exact,rtol=0.,atol=2e-10)
assert choose_key("ratio",0.9,0)>choose_key("ratio",1.,1)
assert choose_key("ratio",0.9,-1)>choose_key("ratio",0.9,0)
assert choose_key("gain",0.9,0)<choose_key("gain",1.,1)
print("PASS: live projected rank updates match dense exact refit; ratio ranking spends resource explicitly; single-row surrogate matches dense Frobenius expansion.")
