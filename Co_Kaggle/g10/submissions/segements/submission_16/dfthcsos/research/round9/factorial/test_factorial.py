"""Small randomized invariant test for joint projection (no chemistry fit)."""
import numpy as np
from factorial import install, ew

rng=np.random.default_rng(8149)
edges=np.asarray([(0,i+1) for i in range(10)])
columns={0,1,7}
# J7 endpoint 0,7 (both coarse) is excluded in production. Test only
# disjoint legal constraints plus a row window straddling one/two body.
locks=[(0,128,1,8,[True,False]),(0,128,2,9,[False,True])]
for bit in (5,6):
    raw=rng.integers(0,1<<bit,(128,10))
    raw=np.where(ew.admissible(raw,bit),raw,raw^(1<<(bit-2)))
    original=ew.project,ew.windows
    install(True,True,columns)
    out=ew.project(raw,edges,bit,locks,np.arange(128))
    assert np.all(ew.admissible(out,bit))
    assert not np.any(out[11:,sorted(columns)]%4)
    ew.validate(out,locks)
    np.testing.assert_array_equal(out,ew.project(out,edges,bit,locks,np.arange(128)))
    ew.project,ew.windows=original
print("joint parity/stride projection: 2 bit widths passed, idempotent and within gauge")
