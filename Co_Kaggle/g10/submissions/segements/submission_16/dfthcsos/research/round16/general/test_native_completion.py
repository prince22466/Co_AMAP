"""Small known-solution fixtures independent of the FeMoCo inputs."""
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from native_completion import Model, linear_completion, FULL
from unlock_sixth import charge

# In the second column, the right-masked low bit differs from column one
# only where free; padded high window must stay exactly zero.
d=np.asarray([[0b10110100,0b00010101,0],[0b10010100,0b00010101,0]],dtype=np.uint64)
allowed=np.asarray([0b00100000,0,0],dtype=np.uint64)
assert linear_completion(d,1,allowed)==(0b00100000,0,0)
assert linear_completion(d,1,np.zeros(3,dtype=np.uint64)) is None
# Each fully fixed high row may be complemented without affecting mixed rank.
assert linear_completion(np.stack((d[0],d[0] ^ np.array([FULL,0,0],dtype=np.uint64))),
                         1,np.zeros(3,dtype=np.uint64))==(0,0,0)
rng=np.random.default_rng(16)
n,j=129,3
words=rng.integers(0,64,(n,7),dtype=np.int64)
dead=rng.random(words.shape)<0.65
m=Model(words,dead,j)
def actual(words):
    return sum(charge(np.ascontiguousarray(d,dtype=np.int64).tobytes(),n,j)[0]
               for d in batch_deltas(words,j))
np.testing.assert_equal(m.words(),words)
over=actual(words)-sum(m.fees)
for k in range(m.k):
    for i in range(6*j):
        m.step(k,i,4)
        after=m.words()
        assert np.all((after==words)|dead)
        assert actual(after)==sum(m.fees)+over
print("PASS: GF(2) known solvable/infeasible constraints, model rank bill equals exact compiler after all 54 edits")
