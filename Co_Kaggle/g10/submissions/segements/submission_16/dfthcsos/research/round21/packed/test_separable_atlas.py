import unittest
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from separable_atlas import apply_words, verify_separability

class SeparableAtlasTest(unittest.TestCase):
    def test_exact_address_arithmetic(self):
        rng=np.random.default_rng(42)
        one=rng.integers(0,64,(76,75))
        template=rng.integers(0,64,(2,64,75))
        offsets=rng.integers(0,64,(11,75))
        old=apply_words(one,template,offsets,696)
        verify_separability(old,one,template,offsets)
        self.assertTrue(np.array_equal(old[:76],one))
        self.assertTrue(np.array_equal(old[128:192],template[0] ^ offsets[2]))
        self.assertTrue(np.array_equal(old[192:256],template[1] ^ offsets[3]))
        self.assertTrue(np.array_equal(old[640:696],(template[0] ^ offsets[10])[:56]))
    def test_interior_offset_is_pure_high_after_delta(self):
        rng=np.random.default_rng(12)
        one=rng.integers(0,64,(76,75))
        template=rng.integers(0,64,(2,64,75))
        offsets=rng.integers(0,64,(11,75))
        old=apply_words(one,template,offsets,696)
        offsets[5] ^= rng.integers(0,64,75)
        new=apply_words(one,template,offsets,696)
        for j in (7,8):
            d=batch_deltas(old,j)^batch_deltas(new,j)
            d=np.pad(d,((0,0),(0,1024-696),(0,0))).reshape(len(d),16,64,j)
            np.testing.assert_array_equal(d,np.broadcast_to(d[:,:,:1],d.shape))
            self.assertTrue(np.any(d))

if __name__=="__main__":
    unittest.main()
