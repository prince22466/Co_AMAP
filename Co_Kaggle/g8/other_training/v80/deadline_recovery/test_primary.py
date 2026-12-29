import ast,types,unittest
from pathlib import Path
import numpy as np
# Extract only pure functions/constants, not inherited notebook classes.
m=ast.parse(Path(__file__).with_name('morning_primary_helpers.py').read_text())
m.body=[n for n in m.body if not isinstance(n,ast.ClassDef)]
ns={'__name__':'morning_pure'}
exec(compile(m,'morning pure','exec'),ns)

class TestMorning(unittest.TestCase):
 def setUp(self):
  self.a=types.SimpleNamespace(AIR=1.,FAN_EFF=.9,AIR_RHO_CP=1.2,COOL_COP=3.5,min_gain_frac=.005)
 def test_coast_at_comfort(self):
  x=np.array([[296.,296.],[296.,296.]]);f=x.copy()
  row=ns['_morning_constant'](self.a,x,f,np.array([.15,.15]),np.array([.7,.7]),285.,285.,np.array([294.,294.]),np.array([298.,298.]),3,1.,.1,4.)
  self.assertIsNotNone(row);self.assertFalse(row[0]);np.testing.assert_equal(row[3],0.)
 def test_cooling_and_quantization(self):
  x=np.array([[299.,297.],[299.,297.]]);f=x+.05
  row=ns['_morning_constant'](self.a,x,f,np.array([.16,.16]),np.array([.7,.7]),285.,285.,np.array([294.,294.]),np.array([298.,298.]),3,1.,.1,4.)
  self.assertIsNotNone(row);self.assertTrue(row[0]);self.assertGreater(row[3][0],row[3][1])
  np.testing.assert_allclose(row[2]*row[1],row[3],atol=1e-12)
  t,_=ns['_morning_predict'](x[1],f[1],np.array([.16,.16]),np.array([.7,.7]),row[3],285.,3)
  self.assertTrue(np.all(t<=298.000002))
 def test_deadline_rejects_insufficient_capacity(self):
  x=np.array([[310.,310.],[310.,310.]]);f=x.copy()
  row=ns['_morning_constant'](self.a,x,f,np.array([.001,.001]),np.array([.7,.7]),285.,285.,np.array([294.,294.]),np.array([298.,298.]),2,1.,.1,4.)
  self.assertIsNone(row)
 def test_synthetic_deadline_plan(self):
  cur=np.array([298.9,297.]);idle=cur+.02;g=np.array([.18,.18]);mem=np.array([.7,.7]);w=np.array([.5,.5])
  plan,reason=ns['_morning_plan'](self.a,cur,idle,g,mem,w,300.,294.,298.,np.array([.05,.05]),3,285.,.7,1.,np.array([.6,.2]),np.array([.6,.2]),np.array([1.,1.,1.]),1.,.1,.7,4.)
  self.assertIsNotNone(plan,reason)
  name,best,ref=plan
  self.assertLess(best[0],ref[0]);self.assertLessEqual(best[1],2e-6)
if __name__=='__main__':unittest.main()
