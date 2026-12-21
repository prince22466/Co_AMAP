"""Exact small controls for the affine physical-bank experiment."""
import unittest
import numpy as np
from affine_dense_bank import span_bound
from affine_offset_oracle import parts,OFFSET,BANK_BITS

class BankTests(unittest.TestCase):
    def test_exact_span_arithmetic(self):
        H=np.diag([4.,2.,1.]);F=np.eye(3)[:2]
        r=span_bound(H,F,1)
        self.assertAlmostEqual(r['unmatched_span_floor_Ha'],1.)
        self.assertAlmostEqual(r['rank_and_span_floor_Ha'],np.sqrt(5.))

    def test_all_live_padded_offset_boundaries(self):
        for a in range(1<<(BANK_BITS+1)):
            zz=((a-OFFSET)%(1<<(BANK_BITS+1)))
            self.assertEqual(((zz>>BANK_BITS)&1)==0,OFFSET<=a<OFFSET+(1<<BANK_BITS))
            borrow=0
            x=0
            for i in range(BANK_BITS):
                aa=(a>>i)&1; s=(OFFSET>>i)&1
                x|=(aa^s^borrow)<<i
                borrow=int((not aa and (s or borrow)) or (s and borrow))
            x|=(((a>>BANK_BITS)&1)^borrow)<<BANK_BITS
            self.assertEqual(x,zz)

    def test_dedicated_and_piecewise_words(self):
        rng=np.random.default_rng(81519)
        for low in (5,9):
            c=rng.integers(32,size=(1<<(9-low),6))
            g=rng.integers(32,size=(low,6))
            rows=c.copy()
            for b in reversed(g):rows=np.stack((rows,rows^b),axis=1).reshape(-1,len(b))
            tab=np.r_[rng.integers(32,size=(76,6)),rows]
            pre,x,y=parts(tab,5,low)
            np.testing.assert_array_equal(x,c)
            np.testing.assert_array_equal(y,g)
            np.testing.assert_array_equal(pre[:76],tab[:76])
            self.assertFalse(np.any(pre[76:]))

if __name__=='__main__':unittest.main()
