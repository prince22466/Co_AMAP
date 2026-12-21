"""Small known-answer tests for precision lattice and incremental exact compiler pricing."""
import unittest
import numpy as np
from asym_precision import at_precision,decode,loss_proxy,Pricing,N,BITS
from quantized_pursuit import quantize

class KnownAnswer(unittest.TestCase):
    def test_exact_precision_lattice(self):
        ang=np.arange(64,dtype=np.int64)
        for q in range(1,6):
            z=at_precision(ang,q)
            self.assertTrue(((z>=0)&(z<32)).all())
            self.assertEqual(len(np.unique(z)),1<<q)
            self.assertEqual(np.count_nonzero(z%(1<<(5-q))),0)
            d=np.minimum((2*z-ang)%64,(ang-2*z)%64)
            self.assertLessEqual(d.max(),1<<(5-q))
    def test_physical_decode_and_local_weight(self):
        ed=np.array([[0,1],[0,2],[1,3]],dtype=int)
        rng=np.random.default_rng(20261221)
        x=rng.normal(size=(60,4));x/=np.linalg.norm(x,axis=1)[:,None]
        code,u=quantize(x,ed,5)
        v,live=decode(code,ed,5,live=True)
        np.testing.assert_array_equal(v,u)
        np.testing.assert_allclose(live[:,0],1.)
        self.assertAlmostEqual(np.linalg.norm(v,axis=1).min(),1.)
        self.assertEqual(loss_proxy(2*code,code,live),0.)
    def test_incremental_repricing_matches_full(self):
        rng=np.random.default_rng(911)
        # 696 addresses use the same live and padding intervals as production.
        t=rng.integers(0,32,(696,75),dtype=np.int64)
        p=Pricing(t,(20,31,15))
        r=p.table(t)
        for i in [0,7,8,66,74]:
            n=rng.integers(0,32,(len(t)-N,),dtype=np.int64)
            w,c=p.replace(t,r,i,n)
            self.assertEqual(c,p.table(w))
            self.assertTrue(np.all(w[:N]==t[:N]))
            self.assertTrue(np.all(np.delete(w,i,axis=1)==np.delete(t,i,axis=1)))

if __name__=='__main__':unittest.main()
