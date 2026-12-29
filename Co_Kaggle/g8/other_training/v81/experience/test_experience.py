import ast,copy,unittest
from pathlib import Path
import numpy as np

# Execute only the standalone helpers, not the inherited notebook policy.
mod=ast.parse(Path(__file__).with_name('experience.py').read_text())
mod.body=[x for x in mod.body if not (isinstance(x,ast.ClassDef) and x.name=='TransferPolicy')]
ns={}
exec(compile(mod,'experience','exec'),ns)
DB=ns['V81Experience']

class TestExperience(unittest.TestCase):
 def setUp(self):
  self.db=DB(2,2,1,capacity=96,bank=24)
  self.x=np.array([[296.,8.,.1,.05,1.,.2,.6,.5,-3.],
                   [295.,9.,.1,.03,1.,.2,.6,.5,-3.]])
  self.pred=np.array([296.,295.]);self.mode=np.ones(2,np.int8)

 def feed(self,n=50,db=None):
  a=self.db if db is None else db
  for k in range(n):
   a.observe(k,self.pred+.2,2.,True)
   a.enqueue(k,self.x,self.pred,self.mode,self.pred,np.zeros(2),np.ones(1,dtype=int),2.,True)

 def test_no_future_label_and_day_wrap(self):
  a=self.db
  a.observe(2015,self.pred,2.,True)
  a.enqueue(2015,self.x,self.pred,self.mode,self.pred,np.zeros(2),np.ones(1,dtype=int),2.,True)
  a.observe(0,self.pred,2.,True)
  self.assertEqual(a.writes,0)
  a.observe(1,self.pred+.2,2.,True)
  self.assertEqual(a.writes,1)
  np.testing.assert_allclose(a.rows[0,:,a.F+1],self.pred+.2,atol=2e-5)

 def test_gap_not_learned(self):
  a=self.db;a.observe(10,self.pred,2.,True)
  a.enqueue(10,self.x,self.pred,self.mode,self.pred,np.zeros(2),np.ones(1,dtype=int),2.,True)
  a.observe(12,self.pred+.2,2.,True)
  self.assertEqual(a.writes,0);self.assertEqual(len(a.pending),0)

 def test_cold_start(self):
  d,m=self.db.interpolate(self.x[None],self.mode[None],np.arange(2))
  self.assertFalse(m.any());self.assertFalse(d.any())

 def test_stable_prequential_improvement(self):
  self.feed()
  a=self.db;d,m=a.interpolate(self.x[None],self.mode[None],np.arange(2))
  self.assertTrue(m.all());np.testing.assert_allclose(d,.2,atol=2e-4)
  self.assertTrue((a.eval_n[1]>=16).all());self.assertTrue((a.err_local[1]<a.err_native[1]).all())
  o=a.rank_delta(np.stack((self.x,self.x)),np.stack((self.mode,self.mode)),np.arange(2),np.ones(2,bool))
  self.assertIsNotNone(o);np.testing.assert_allclose(o,.2,atol=2e-4)

 def test_extrapolation_and_mode_abstain(self):
  self.feed()
  x=self.x.copy();x[:,1]+=50.
  d,m=self.db.interpolate(x[None],self.mode[None],np.arange(2))
  self.assertFalse(m.any());self.assertFalse(d.any())
  d,m=self.db.interpolate(self.x[None],np.zeros((1,2),int),np.arange(2))
  self.assertFalse(m.any())

 def test_no_unmatched_candidate_advantage(self):
  self.feed();x=self.x.copy();x[:,1]+=50.
  self.assertIsNone(self.db.rank_delta(np.stack((self.x,x)),np.ones((2,2),int),np.arange(2),np.ones(2,bool)))

 def test_unstable_headcount_logged_not_trained(self):
  a=self.db;a.observe(1,self.pred,2.,True)
  a.enqueue(1,self.x,self.pred,self.mode,self.pred,np.zeros(2),np.ones(1,dtype=int),2.,True)
  a.observe(2,self.pred,3.,True);a.observe(3,self.pred+.2,2.,True)
  self.assertEqual(a.writes,1);self.assertTrue((a.index==-1).all())

 def test_bounded_overwrite_and_snapshot(self):
  self.feed(200)
  a=self.db;self.assertIs(copy.deepcopy(a),a)
  self.assertEqual(a.rows.shape[0],96)
  self.assertEqual(a.writes,198)
  self.assertLess(a.index.max(),96)
  self.assertTrue((a.index>=-1).all())
  d,m=a.interpolate(self.x[None],self.mode[None],np.arange(2))
  self.assertTrue(m.all());np.testing.assert_allclose(d,.2,atol=2e-4)
  for x in a.index.reshape(-1,a.bank):
   live=x[x>=0];self.assertEqual(len(live),len(set(live)))

if __name__=='__main__':unittest.main()
