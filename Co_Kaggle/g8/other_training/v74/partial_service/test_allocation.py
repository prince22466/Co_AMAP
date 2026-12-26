import ast, pathlib, unittest, math, numpy as np
tree=ast.parse(pathlib.Path(__file__).with_name('allocation_overlay.py').read_text())
tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef)]
exec(compile(tree,'<allocation helper>','exec'))
class Tests(unittest.TestCase):
 def propose(self,p=(.8,0),v=(.5,.2),supply=285.,idle=(294.,295.),f=1.):
  a=np.array([.2,.1]);val=np.array(v);i=np.array(idle);gain=np.array([.1,.1])
  return equivalent_air_proposal(a,val,2.,supply,350.,350.,i,gain,np.array(p),1.,.1,.1,.05,315.,f)
 def test_equivalent(self):
  r=self.propose();self.assertIsNotNone(r)
  pk,dm,ar,v=r
  self.assertLess(ar[0],.2);self.assertAlmostEqual(ar[1],.1,places=7)
  self.assertLessEqual(v.sum(),.7);self.assertLessEqual(v.max(),.5)
  a=np.array([.2,.1]);origv=np.array([.5,.2]);idle=np.array([294.,295.]);g=.1
  t1=(idle+g*(a*285+np.minimum(origv*3.25,a*30)))/(1+g*a)
  t2=(idle+g*(ar*285+np.minimum(v*3.25,ar*30)))/(1+g*ar)
  self.assertTrue(np.allclose(t1,t2,rtol=0.,atol=1.e-8))
 def test_no_probability(self):self.assertIsNone(self.propose(p=(0,0)))
 def test_invalid_probability(self):self.assertIsNone(self.propose(p=(1.1,0)))
 def test_cooling_floor(self):self.assertIsNone(self.propose(p=(1,1),v=(0,0)))
 def test_half(self):
  r=self.propose();h=self.propose(f=.5)
  self.assertIsNotNone(h);self.assertGreater(h[2][0],r[2][0])
if __name__=='__main__':unittest.main()
