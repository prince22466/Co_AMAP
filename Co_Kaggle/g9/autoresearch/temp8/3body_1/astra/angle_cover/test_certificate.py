import copy,gzip,json,os,unittest
from pathlib import Path
from certificate import replay,verify
ROOT=Path(__file__).parent
class CertTests(unittest.TestCase):
 def setUp(self):self.r=json.load(gzip.open(ROOT/'n219_band.json.gz','rt'))[0]
 def test_known(self):self.assertEqual(replay(self.r),217)
 def test_control(self):
    for d in json.loads((ROOT/'controls.json').read_text()):self.assertEqual(replay(d['certificate']),9)
 def test_invalid(self):
    src=self.r
    cases=[{'q':0},{'q':True},{'px':4},{'py':0.5},{'lo':'-1/100'},{'hi':'4/5'},{'hi':0},{'L':0},{'lo':.04},{'z':[]},{'bound':1.2},{'z':[src['z'][0]]*2},{'z':[[0.0,0,1]]},{'z':[[0,0,2.1]]},{'z':[[0,0,-1]]},{'z':[[0,0,1]]},{'L':'0.00001','q':100,'lo':0,'hi':0}]
    for bad in cases:
        with self.subTest(bad=str(bad)[:40]), self.assertRaises((ValueError,ZeroDivisionError)):replay(src|bad)
if __name__=='__main__':unittest.main()
