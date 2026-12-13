import os
from pathlib import Path
import unittest
import numpy as np
from screen import window
from refit import checks

class TestScreen(unittest.TestCase):
    def test_strict_window(self):
        p=np.array([[x+.5,y+.5,0.]for x in range(3)for y in range(3)])
        result,b=window(Path(os.environ["CROP_BIN"]),p,[(4,2.1),(8,2.9),(9,3.01)])
        self.assertEqual([x[1] for x in result],[4,4,9])
        _,_,x,y=result[0]
        mask=(b[:,0]>=x-1e-10)&(b[:,1]<=x+2.1+1e-10)&(b[:,2]>=y-1e-10)&(b[:,3]<=y+2.1+1e-10)
        self.assertTrue(all(c["reason"]=="ok" for c in checks(p[mask]).values()))

if __name__=="__main__":
    unittest.main()
