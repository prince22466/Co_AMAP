import numpy as np
from group_witness import witness

# Group-blind union is full but there is no coupling between the two groups.
t=np.array([[1.,.1],[.1,1.]])
a=witness(t,[np.eye(2)[[0]],np.eye(2)[[1]]],4)
assert a['reject']
assert a['same_geometry_group_blind_floor_Ha'] < 1.e-8
assert abs(a['best']['psd_floor_Ha']-np.sqrt(.02)) < 1.e-7

# Nonorthogonal overlapping groups, known exact span: explicitly solve using
# unconstrained signed coefficient matrices and compare projected residual.
rng=np.random.default_rng(42)
g=[rng.normal(size=(2,6)) for _ in range(3)]
x=rng.normal(size=(3,6))
t=x.T@x
mats=[]
for f in g:
    for i in range(len(f)):
        for j in range(i+1):
            m=np.outer(f[i],f[j])
            mats.append(((m+m.T)*.5).ravel())
ops=np.column_stack(mats)
fit=np.linalg.lstsq(ops,t.ravel(),rcond=None)[0]
err=np.linalg.norm(t.ravel()-ops@fit)
b=witness(t,g,160)
np.testing.assert_allclose(b['trace'][-1]['signed_residual_Ha'],err,atol=1.e-7,rtol=0)
assert b['best']['psd_floor_Ha'] <= np.linalg.norm(t)
np.testing.assert_allclose(b['trace'][-1]['psd_floor_Ha'],err,atol=1.e-7,rtol=0)

# A genuinely achievable fit must not be spuriously rejected.
y=g[0][0]+2*g[0][1]
true=np.outer(y,y)+np.outer(g[1][0],g[1][0])
c=witness(true,g,160)
assert not c['reject']
assert c['best']['psd_floor_Ha'] < 1.e-7
print('PASS: missing coupling, explicit signed projection, and feasible PSD controls')
