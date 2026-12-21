"""Small algebra tests for split-address gain and Frobenius acceptance."""
import numpy as np
from walsh_unlock import masks_for, gram_move_delta, choose
rng=np.random.default_rng(907)
n=1024
m=masks_for(np.arange(n))
np.testing.assert_equal(m[::2]^m[1::2],True)
assert np.all(m.sum(axis=1)==512)
# One reusable low pattern times arbitrary high-window membership is
# exactly rank one over GF(2); clipping the last partial raises rank by at most one.
for j in range(len(m)):
    physical=m[j].reshape(16,64)&np.isin(np.arange(16),[0,2,7,10])[:,None]
    r=physical.reshape(-1).copy()
    r[681:]=False
    assert len(np.unique(r.reshape(16,64),axis=0))<=3
# Exact acceptance formula for a block replacement vs dense reconstruction.
for _ in range(16):
    x=rng.normal(size=(6,17));y=rng.normal(size=(6,17));t=rng.normal(size=(17,17));t=(t+t.T)/2
    from_res=t-x.T@x
    to_res=t-y.T@y
    np.testing.assert_allclose(gram_move_delta(from_res,x,y),
        np.square(to_res).sum()-np.square(from_res).sum(),atol=2e-10)
# A handed benefit pattern in exactly one window should be selected with
# the corresponding sign, bit two and named physical orbital column.
ids=np.arange(128)
p=masks_for(ids)
w=np.zeros((4,32,1),dtype=np.int64)
g=np.zeros((128,1));g[:64,0]=np.where((ids[:64]&2)!=0,-4,4)
moves=choose(g,w,ids,p,"windowed",24)
assert moves[0][0]==2 and moves[0][1]==0 and moves[0][3]==(0,)
np.testing.assert_array_equal(moves[0][4],(ids<64)&((ids&2)!=0))
print("PASS: 126 parity patterns, clipping bound, 16 exact acceptance identities, and signed screen")
