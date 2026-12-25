"""Actual organizer adapter / exact provisional repaired V71 transaction fixture.
No simulator, no training or real performance claims. Deliberately force the
V71 rollback API branch with fictional observations and learned-backend stub.
"""
import unittest
from unittest.mock import patch
import numpy as np
from test_gateway_fixture import gateway,call,obs,FakeDirect
class TestPhysicalRollback(unittest.TestCase):
 def test_physical_measured_tank_and_selected_inference_state_survive_rollback(self):
  captured=[]
  class RecordingBackend(FakeDirect):
   def __init__(self,a):
    super().__init__(a);self.calls=0
   def reset(self):
    self.calls=0
   def step(self,X,G,raw_schedule=None):
    self.calls+=1
    captured.append(dict(calls=self.calls,physical=float(G[6]),history=np.asarray(X[:,25:34],float).copy()))
    return super().step(X,G,raw_schedule)
  with gateway('physical_rollback') as g:
   g[2].V72Backend=RecordingBackend
   for t in range(3):old=call(g,obs(t,water=345.),t==0)
   policy=g[0]._policy;s=policy.storage_safety;actor=policy.actor
   initial_count=actor._v72_model.calls;initial_ticks=policy.v72_diagnostics['decisions']
   assert initial_count>0
   before=len(captured)
   def fixture_prepare(b,o,a):
    s.actual=345.;s.reference=340.;s.valid=True;s.rates=(2.,2.)
   # Real V71 get_action does the copy and virtual tank dispatch itself;
   # only the state proof and transaction acceptance are synthetic here.
   with patch.object(s,'prepare',side_effect=fixture_prepare),patch.object(s,'supports_stock',return_value=True),patch.object(s,'decide',return_value=(None,None,None)):
    action=call(g,obs(3,water=345.))
   chosen=policy.actor
   self.assertIsNot(chosen,actor)
   self.assertEqual(len(captured)-before,2)
   self.assertEqual([x['physical'] for x in captured[before:]],[345.,345.])
   self.assertEqual([x['calls'] for x in captured[before:]],[initial_count+1,initial_count+1])
   self.assertEqual(chosen._v72_model.calls,initial_count+1)
   self.assertEqual(policy.v72_diagnostics['decisions'],initial_ticks+1)
   self.assertEqual(chosen.ctx_tank,345.)
   self.assertEqual(chosen._v72_last['vacant'].tolist(),[True,False])
   self.assertEqual(chosen._v72_history[-1][0].tobytes(),action['continuous_action'].tobytes())
   self.assertEqual(chosen._v72_history[-1][1].tobytes(),action['discrete_action'].tobytes())
   self.assertEqual(chosen._v72_history[-2][0].tobytes(),old['continuous_action'].tobytes())
   self.assertIsNone(chosen._v72_gateway_observation)
   self.assertIsNone(actor._v72_gateway_observation)
 def test_physical_tank_not_virtual_when_transaction_keeps_speculative_actor(self):
  captured=[]
  class RecordingBackend(FakeDirect):
   def step(self,X,G,raw_schedule=None):
    captured.append(float(G[6]))
    return super().step(X,G,raw_schedule)
  with gateway('physical_retain') as g:
   g[2].V72Backend=RecordingBackend
   for t in range(3):call(g,obs(t,water=345.),t==0)
   p=g[0]._policy;s=p.storage_safety;a=p.actor
   def fixture_prepare(b,o,actor):
    s.actual=345.;s.reference=340.;s.valid=True;s.rates=(2.,2.)
   def fixture_decide(b,o,actor,native):
    return native,330.+20.*float(native['continuous_action'][b.water_supply]),False
   with patch.object(s,'prepare',side_effect=fixture_prepare),patch.object(s,'supports_stock',return_value=True),patch.object(s,'decide',side_effect=fixture_decide):
    result=call(g,obs(3,water=345.))
   self.assertIs(p.actor,a)
   self.assertAlmostEqual(a.ctx_tank,340.)
   self.assertEqual(captured[-1],345.)
   self.assertEqual(a._v72_history[-1][0].tobytes(),result['continuous_action'].tobytes())
   self.assertIsNone(a._v72_gateway_observation)
if __name__=='__main__':unittest.main()
