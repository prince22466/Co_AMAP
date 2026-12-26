import ast, pathlib, unittest, numpy as np, math
src=pathlib.Path(__file__).with_name('partial_overlay.py').read_text()
tree=ast.parse(src)
tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='partial_targets']
exec(compile(tree,'<functions>','exec'))
class Tests(unittest.TestCase):
 def run_arm(self,*,l=294.1,h=298.9,c=294.5,i=294.0,m=294.5,s=.02,mem=.3,g=.1,p=.8,u=.0,v=True,two_step=False):
  return partial_targets(*[np.array([x]) for x in (l,h,c,i,m,s,mem,g,p,u,v)],294.,299.,two_step=two_step)
 def test_heat(self):
  l,h=self.run_arm();self.assertAlmostEqual(l[0],294.052);self.assertEqual(h[0],298.9)
 def test_cool(self):
  l,h=self.run_arm(c=298.5,i=299.,m=298.5);self.assertEqual(l[0],294.1);self.assertAlmostEqual(h[0],298.948)
 def test_uncertainty(self):
  l,h=self.run_arm(s=.08);self.assertEqual(l[0],294.1)
 def test_two_step_guard(self):
  l,h=self.run_arm(two_step=True);self.assertEqual(l[0],294.1)
 def test_zero_memory(self):
  l,h=self.run_arm(two_step=True,mem=0);self.assertEqual(l[0],294.1)
 def test_unoccupied(self):
  l,h=self.run_arm(l=290,h=303);self.assertEqual(l[0],290);self.assertEqual(h[0],303)
 def test_native_mask_boundary(self):
  for l in (293.49,293.50):
   a,z=partial_targets(*[np.array([x]) for x in (l,297.60,294.5,293.,294.5,.02,.3,.1,.9,.0,True)],294.,297.,two_step=False)
   self.assertEqual(a[0],l);self.assertEqual(z[0],297.60)
   self.assertEqual((a[0]<293.5 and z[0]>297.5),(l<293.5))
 def test_no_demand(self):
  l,h=self.run_arm(c=296,i=296,m=296);self.assertEqual(l[0],294.1);self.assertEqual(h[0],298.9)
 def test_uncertain(self):
  for kw in [dict(p=0),dict(u=1),dict(v=False),dict(m=293),dict(s=float('nan'))]:
   l,h=self.run_arm(**kw);self.assertEqual(l[0],294.1)
 def test_no_reverse(self):
  l,h=self.run_arm(i=294.08,p=1);self.assertAlmostEqual(l[0],294.08)
if __name__=='__main__':unittest.main()
