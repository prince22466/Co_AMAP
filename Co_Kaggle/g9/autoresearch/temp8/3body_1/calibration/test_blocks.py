import unittest
import numpy as np
from scipy.spatial.distance import pdist
from blocks import block_model,group_labels,fit_blocks
from refit import checks,refit

class TestBlocks(unittest.TestCase):
    def test_isometry_and_cap(self):
        p=np.array([[.51,.51,0],[1.53,.51,0],[.51,1.53,0],[1.53,1.53,0]])
        labels=group_labels(p,2,7)
        self.assertLessEqual(np.bincount(labels).max(),2)
        q,_=block_model(p,labels)(np.tile([.05,-.03,.22],1+labels.max()))
        for i in set(labels):
            self.assertTrue(np.allclose(pdist(q[labels==i,:2]),pdist(p[labels==i,:2])))
        r=refit(fit_blocks(p,labels,2.2),2.2,.19)
        self.assertIsNotNone(r)
        self.assertTrue(all(c["reason"]=="ok" for c in checks(r[1]).values()))

if __name__=="__main__":
    unittest.main()
