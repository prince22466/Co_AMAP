"""Credit is time- and unit-specific, and current comfort evidence can cancel it."""
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
class Parent:
 def reset(self):
  self.decisions={}
 def dispatch(self,unit,out,current,demand,lower,lo,hi,c,d,*,flush_only=False):
  self.calls+=1
  return (1,2,3)
class T(unittest.TestCase):
 def setUp(self):
  # Isolate the explicit coast overlay; inherited MPC is a spy, not a simulator.
  src=Path(__file__).with_name('coast3.py').read_text()
  start=src.rindex('    def reset(self):')
  scope=dict(Parent=Parent,np=np);exec('class X(Parent):\n'+src[start:],scope)
  a=self.a=scope['X']();self.unit={};a.reset();a.response=SimpleNamespace(steps=2,gain=np.array([.3]),sigma=np.array([.04]))
  a.ctx_now=a.ctx_soon=True;a.ctx_people=1;a.baseline=SimpleNamespace(comfort=(294.,297.))
  a.slices={id(self.unit):slice(None)};a.calls=0
 def call(self,x,idle,fl=False):
  lo=np.array([294.04]);hi=np.array([296.96])
  return self.a.dispatch(self.unit,270.,np.array([x]),np.zeros(1),(lo-idle)/self.a.response.gain,lo,hi,{}, {}, flush_only=fl)
 def test_earned_safe_credit(self):
  self.a._v70_commits[id(self.unit)]=3
  ar,it,vl=self.call(295.,294.5)
  self.assertFalse(ar.any() or it.any() or vl.any());self.assertEqual(self.a.calls,0)
 def test_updates_emergencies_overrule_credit(self):
  self.a._v70_commits[id(self.unit)]=3
  self.assertEqual(self.call(295.,293.95),(1,2,3)); self.assertEqual(self.a.calls,1)
  self.assertNotIn(id(self.unit),self.a._v70_commits)
 def test_expired_or_flush_cannot_turn_off(self):
  self.a._v70_commits[id(self.unit)]=1
  self.assertEqual(self.call(295.,295.),(1,2,3))
  self.a._v70_commits[id(self.unit)]=3
  self.assertEqual(self.call(295.,295.,True),(1,2,3))
if __name__=='__main__':unittest.main()
