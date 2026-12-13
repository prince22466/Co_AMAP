import unittest
import numpy as np
from eject import stress,trial
from pathlib import Path
from tempfile import TemporaryDirectory

class TestEject(unittest.TestCase):
    def test_strain(self):
        p=np.array([[.25,.25,0],[.35,.35,0],[2.,2.,0]])
        x=stress(p,3.)
        self.assertGreater(min(x[:2]),x[2])

    def test_unit_reseat(self):
        base=np.array([[.52,.52,0],[1.54,.52,0],[.52,1.54,0],[1.54,1.54,0]])
        with TemporaryDirectory() as d:
            args=(base,2.4,2.27,0,3,False,Path(d))
            result=trial(args)
            self.assertIn("offer",result)
            self.assertTrue(all(c["reason"]=="ok" for c in result["v20"].values()))

if __name__=="__main__":
    unittest.main()
